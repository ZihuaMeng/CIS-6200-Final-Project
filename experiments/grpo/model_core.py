"""Pinned 7B on-policy sampling and first-EOS likelihoods for a hosted L4."""
import hashlib
import math
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList
from transformers.generation.stopping_criteria import EosTokenCriteria, StoppingCriteriaList

from adapters import MODEL, SHA, install_adapters
from reward import score

CAP = 256
MICROBATCH = 2
RNG_ROOT = None  # Set by Trial for each run, before sampling.


def stream_seed(phase, step, qid, block):
    if RNG_ROOT is None:
        raise RuntimeError('Sampling requires a run seed')
    name = f'{RNG_ROOT}|{phase}|{step}|{qid}|{block}'
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'big') % (2**63 - 1)


class SelectedLogP(LogitsProcessor):
    """Retain just the chosen-token log likelihoods and one set of next-token logits."""
    def __init__(self):
        self.previous = None
        self.selected = []

    def collect(self, ids):
        if self.previous is not None:
            self.selected.append(self.previous.gather(1, ids[:, -1:]).squeeze(-1))

    def __call__(self, input_ids, scores):
        self.collect(input_ids)
        self.previous = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, seq):
        self.collect(seq)
        return torch.stack(self.selected, dim=1).cpu().tolist()


class Policy:
    def __init__(self, rows):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=SHA, trust_remote_code=False, use_fast=True)
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=SHA, trust_remote_code=False, torch_dtype=torch.bfloat16,
            use_safetensors=True, device_map={'': 'cuda:0'}, attn_implementation='sdpa',
        )
        if m.config._commit_hash != SHA or m.num_parameters() != 7_615_616_512:
            raise ValueError('Unexpected model identity')
        if not all(p.dtype == torch.bfloat16 and p.device.type == 'cuda' for p in m.parameters()):
            raise ValueError('Expected an entirely BF16 CUDA base')
        self.model = m
        self.named = install_adapters(torch, m)
        self.params = [p for _, p in self.named]
        eos = m.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        if not self.eos or not all(0 <= i < m.config.vocab_size for i in self.eos):
            raise ValueError('Invalid EOS ids')
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0]
        self.config = GenerationConfig(
            do_sample=True, temperature=1., top_p=1., top_k=0, num_beams=1, repetition_penalty=1.,
            max_new_tokens=CAP, min_new_tokens=0, pad_token_id=self.pad,
            eos_token_id=self.eos, bos_token_id=self.tokenizer.bos_token_id, use_cache=True,
        )
        self.prompts = {
            row['id']: self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': row['prompt']}], tokenize=True, add_generation_prompt=True,
            )
            for row in rows
        }
        if not all(0 < len(ids) <= 1024 for ids in self.prompts.values()):
            raise ValueError('Malformed prompt length')
        # The override is used ONLY by stopping_criteria. No logits processor is given this ID.
        # Transformers 4.57.1 resolves duplicate criterion types in favor of the custom object.
        self.physical_eos = EosTokenCriteria(m.config.vocab_size)
        merged = m._merge_criteria_processor_list(
            StoppingCriteriaList([EosTokenCriteria(self.eos)]), StoppingCriteriaList([self.physical_eos]),
        )
        if len(merged) != 1 or merged[0] is not self.physical_eos:
            raise RuntimeError('Custom fixed-work stopping mechanism unsupported')

    def metadata(self):
        return dict(model=MODEL, revision=SHA, eos_ids=self.eos, pad=self.pad, prompt_ids=self.prompts,
                    generation=self.config.to_dict(), coordinates=[(name, list(p.shape)) for name, p in self.named],
                    trainable=sum(p.numel() for p in self.params), rng_root=RNG_ROOT)

    def vector(self, gradients=False):
        tensors = [p.grad if gradients else p for p in self.params]
        if any(t is None for t in tensors):
            raise RuntimeError('Unconnected adapter coordinate')
        v = torch.cat([t.detach().reshape(-1) for t in tensors]).cpu().numpy().copy()
        if v.dtype != np.float32 or not np.isfinite(v).all():
            raise ArithmeticError('Nonfinite or non-FP32 adapter coordinates')
        return v

    def sample(self, row, phase, step, block_id, size):
        qid = row['id']
        prefix = self.prompts[qid]
        ids = torch.tensor([prefix] * size, device='cuda')
        fixed = phase == 'probe'
        seed = stream_seed(phase, step, qid, block_id)
        recorder = SelectedLogP()
        kwargs = {'stopping_criteria': StoppingCriteriaList([self.physical_eos])} if fixed else {}
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
            torch.cuda.manual_seed(seed)
            seq = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=self.config,
                use_model_defaults=False, logits_processor=LogitsProcessorList([recorder]), **kwargs,
            )
            selected = recorder.finish(seq)
        tokens = seq[:, len(prefix):].cpu().tolist()
        physical = len(tokens[0])
        if fixed and (physical != CAP or size != 8):
            raise RuntimeError('Unmatched physical probe sampling cost')
        batch = []
        for index, (yy, lps) in enumerate(zip(tokens, selected)):
            stop = next((j for j, token in enumerate(yy) if token in self.eos), None)
            capped = stop is None
            sample = yy if capped else yy[:stop + 1]
            if len(yy) != len(lps) or (capped and len(yy) != CAP):
                raise RuntimeError('Malformed sampled token stream')
            text = self.tokenizer.decode(yy if capped else yy[:stop], skip_special_tokens=False)
            grade = score(row, text, truncated=capped)
            if grade['reward'] not in (0, 1) or (capped and grade['reward']):
                raise RuntimeError('Invalid registered score')
            batch.append(dict(id=qid, phase=phase, step=step, block_id=block_id, sample=index,
                              seed=seed, tokens=sample, sampled_logps=lps[:len(sample)], text=text,
                              truncated=capped, score=grade))
        torch.cuda.synchronize()
        return batch, dict(generation_seconds=time.monotonic() - start, generated_answers=size,
                           generated_tokens=sum(len(r['tokens']) for r in batch),
                           decode_steps=physical, padded_decode_token_positions=size * physical,
                           prefill_token_positions=size * len(prefix))

    def backward(self, qid, recs, coeffs, fixed):
        prefix = self.prompts[qid]
        length = CAP if fixed else max(len(r['tokens']) for r in recs)
        batch = len(recs)
        labels = torch.full((batch, length), self.pad, device='cuda', dtype=torch.long)
        valid = torch.zeros((batch, length), device='cuda', dtype=torch.bool)
        original = torch.zeros((batch, length), device='cuda', dtype=torch.float32)
        for i, r in enumerate(recs):
            n = len(r['tokens'])
            labels[i, :n] = torch.tensor(r['tokens'], device='cuda')
            valid[i, :n] = True
            original[i, :n] = torch.tensor(r['sampled_logps'], device='cuda')
        ids = torch.cat((torch.tensor([prefix] * batch, device='cuda'), labels[:, :-1]), dim=1)
        # Dense padded teacher-forcing keeps compute matched. Padded tokens follow natural
        # EOS and cannot influence earlier logits under the causal attention mask.
        logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, logits_to_keep=length).logits
        if tuple(logits.shape[:2]) != (batch, length):
            raise RuntimeError('Misaligned teacher-forced logits')
        lps = -torch.nn.functional.cross_entropy(
            logits.float().reshape(batch * length, -1), labels.reshape(-1), reduction='none',
        ).view(batch, length)
        err = ((lps.detach() - original).abs() * valid).sum(dim=1) / valid.sum(dim=1)
        max_mean_error = float(err.max())
        if not math.isfinite(max_mean_error) or max_mean_error > 0.15:
            raise RuntimeError(f'Generation/replay mismatch: {qid}, {max_mean_error}')
        weighted = torch.tensor(coeffs, dtype=torch.float32, device='cuda')
        ((lps * valid).sum(dim=1) * weighted).sum().backward()
        return max_mean_error

    def probe(self, row, records):
        if len(records) != 8:
            raise ValueError('Expected 8 records per probe block')
        rr = np.array([r['score']['reward'] for r in records], dtype=np.float64)
        weights = (rr - rr.mean()) / (len(rr) - 1)
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        discrepancy = []
        for i in range(0, len(records), MICROBATCH):
            discrepancy.append(self.backward(row['id'], records[i:i + MICROBATCH],
                                             weights[i:i + MICROBATCH], True))
        g = self.vector(gradients=True)
        if rr.min() == rr.max() and np.any(g):
            raise RuntimeError('Constant-reward block must have exactly zero sample covariance')
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return g, dict(backward_seconds=time.monotonic() - start, backward_calls=len(discrepancy),
                       max_sequence_mean_abs_logp_replay_error=max(discrepancy),
                       padded_teacher_token_positions=len(rr) * (len(self.prompts[row['id']]) + CAP - 1),
                       success_count=int(rr.sum()), microbatch=MICROBATCH)

    def update(self, groups):
        self.model.zero_grad(set_to_none=True)
        reports = []
        for row, records in groups:
            rr = np.array([r['score']['reward'] for r in records], dtype=np.float64)
            if len(rr) != 4 or len(groups) != 4:
                raise ValueError('Expected 4 prompts and 4 completions per training prompt')
            errors = []
            if rr.std(ddof=0) > 0:
                coeffs = (rr - rr.mean()) / rr.std(ddof=0) / (len(groups) * len(records))
                for record, coeff in zip(records, coeffs):
                    errors.append(self.backward(row['id'], [record], [coeff], False))
            reports.append(dict(id=row['id'], n=len(rr), correct=int(rr.sum()),
                                backward_calls=len(errors), max_mean_replay_error=max(errors, default=None)))
        before = [p.detach().clone() for p in self.params]
        grad2 = sum(float(p.grad.detach().double().square().sum()) for p in self.params if p.grad is not None)
        with torch.no_grad():
            for p in self.params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=0.02)
            delta2 = sum(float((p - old).double().square().sum()) for p, old in zip(self.params, before))
            dot = sum(float(((p - old).double() * p.grad.double()).sum()) for p, old in zip(self.params, before) if p.grad is not None)
        if not math.isfinite(delta2 + grad2) or not math.isclose(dot, 0.02 * grad2, rel_tol=1e-3, abs_tol=1e-14):
            raise ArithmeticError('Training displacement failed SGD-ascent consistency check')
        self.model.zero_grad(set_to_none=True)
        return dict(groups=reports, score_gradient_norm=math.sqrt(grad2),
                    measured_adapter_displacement=math.sqrt(delta2), dot_with_ascent_gradient=dot)
