"""Frozen base, rank-eight LoRA on the final two Qwen attention layers."""
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
SHA = 'a09a35458c702b33eeacc393d103063234e8bc28'
SETTINGS = dict(lora_rank=8, lora_alpha=16, last_layers=2, modules=["q_proj", "v_proj"],
                lora_seed=20261130)


def install_adapters(torch, model):
    class Adapter(torch.nn.Module):
        def __init__(self, base, gen):
            super().__init__()
            self.base = base
            rank = SETTINGS['lora_rank']
            a = torch.empty((rank, base.in_features), dtype=torch.float32, device='cpu')
            a.uniform_(-base.in_features**-.5, base.in_features**-.5, generator=gen)
            self.A = torch.nn.Parameter(a.to(device=base.weight.device))
            self.B = torch.nn.Parameter(torch.zeros((base.out_features, rank), device=base.weight.device, dtype=torch.float32))

        def forward(self, x):
            linear = torch.nn.functional.linear
            correction = linear(linear(x.float(), self.A), self.B)
            return self.base(x) + (correction * (SETTINGS['lora_alpha'] / SETTINGS['lora_rank'])).to(x.dtype)

    model.requires_grad_(False)
    layers = model.model.layers
    gen = torch.Generator(device='cpu').manual_seed(SETTINGS['lora_seed'])
    for layer in list(layers)[-SETTINGS['last_layers']:]:
        for key in SETTINGS['modules']:
            base = getattr(layer.self_attn, key)
            assert isinstance(base, torch.nn.Linear)
            setattr(layer.self_attn, key, Adapter(base, gen))
    model.eval()
    assert model.config.attention_dropout == 0
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len(named) == SETTINGS['last_layers'] * len(SETTINGS['modules']) * 2
    assert all(p.dtype == torch.float32 and p.device.type == 'cuda' for _, p in named)
    return named
