"""Numeric final-answer reward; reference access occurs only after extraction."""
from fractions import Fraction
import re

from numeric import NUMBER, numeric, score_gsm8k


# Populated from panel.json before checking fixtures and generating answers.
UNITS = {}
MONEY = set()
BOX = re.compile(r"\\boxed\b")
HASH = re.compile(r"(?m)^\s*####[ \t]+")
LABEL = re.compile(r"\b(?:the\s+)?(?:final\s+)?(?:numerical\s+)?answer\s*(?:is\b|equals\b|:)\s*:?\s*", re.I)
UNSAFE = re.compile(r"\b(?:if|unless|maybe|perhaps|hypothetical|incorrect|wrong|not|instead of|might be|could be|not sure|either|or)\b", re.I)
CUE = re.compile(r"^\s*(?:therefore|thus|hence|so|in conclusion|in total|altogether)\b[, :]*", re.I)
UNIT_TAIL = r"(?:\s+(?:in total|altogether|in all))?"
MATH_END = re.compile(r"(?:\\[\])]|\$|\*\*)+\s*$")
MATH_BEGIN = re.compile(r"^(?:\\[\[(]|\$\$|\*\*)+\s*")
FRAC = re.compile(r"\\(?:d?frac|tfrac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}")
TEX_TEXT = re.compile(r"\\(?:text|mathrm)\s*\{([A-Za-z ]+)\}")
# Monetary '$' in an answer must not be stripped as if it were display math.
DISPLAY_WRAP = re.compile(r"^\$(.+)\$$", re.S)


def strip_math(text):
    text = text.strip()
    text = DISPLAY_WRAP.sub(r"\1", text)
    text = text.replace(r"\$", "$").replace(r"\,", " ").replace(r"\;", " ")
    text = FRAC.sub(r"\1/\2", text)
    text = TEX_TEXT.sub(r" \1 ", text).replace("−", "-")
    return " ".join(text.split())


def boxed_fields(text):
    out = []
    for mark in BOX.finditer(text):
        brace = mark.end()
        while brace < len(text) and text[brace].isspace():
            brace += 1
        if brace == len(text) or text[brace] != "{":
            return None
        depth = 1
        for i in range(brace + 1, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                out.append((mark.start(), i + 1, text[brace + 1:i]))
                break
        else:
            return None
    return out


def parse_quantity(qid, text):
    currency = r"(?:\$\s*)?" if qid in MONEY else ""
    unit = UNITS[qid]
    raw = strip_math(text)
    m = re.fullmatch(currency + rf"({NUMBER})(?:\s+({unit}))?" + UNIT_TAIL, raw, re.I)
    return numeric(m[1]) if m else None


def unframe(text):
    text = text.strip().rstrip(".!").strip()
    text = MATH_END.sub("", text).strip().rstrip(".!").strip()
    return MATH_BEGIN.sub("", text).strip()


def plain_final(qid, line):
    line = unframe(line)
    # Full-line answers and explicit labels must have precisely one quantity.
    value = parse_quantity(qid, line)
    if value is not None:
        return value, "standalone"
    labels = list(LABEL.finditer(line))
    if labels and not UNSAFE.search(line):
        if len(labels) == 1:
            return parse_quantity(qid, unframe(line[labels[0].end():])), "label"
        return None, None
    # A verbal conclusion must end in an explicit target unit. If it contains
    # competing numbers or an equation, this fallback deliberately abstains.
    if not CUE.match(line) or UNSAFE.search(line):
        return None, None
    body = strip_math(CUE.sub("", line, count=1))
    nums = list(re.finditer(NUMBER, body))
    if len(nums) != 1 or any(s in body for s in ("=", "%", "<", ">")):
        return None, None
    num = nums[0]
    tail = body[num.end():].strip()
    if not re.fullmatch(UNITS[qid] + UNIT_TAIL, tail, re.I):
        return None, None
    if not re.fullmatch(r"[A-Za-z ,’'\-$]*", body[:num.start()]):
        return None, None
    return parse_quantity(qid, body[num.start():]), "target_conclusion"


def extract(row, text, truncated=False):
    qid = row["id"]
    if truncated:
        return None, None, "length_cap"
    if not text.strip():
        return None, None, "missing_field"
    boxes = boxed_fields(text)
    if boxes is None:
        return None, "box", "malformed_field"
    hashes = list(HASH.finditer(text))
    if hashes and (boxes or len(hashes) != 1):
        return None, None, "ambiguous_fields"
    if boxes:
        start, end, content = boxes[-1]
        prefix = text[:start]
        current = prefix.rsplit("\n", 1)[-1]
        phrase = re.split(r"[.!?;]\s+", current)[-1]
        if UNSAFE.search(phrase):
            return None, "box", "qualified_claim"
        suffix = unframe(text[end:].replace(r"\]", " ").replace(r"\)", " "))
        suffix = suffix.replace("**", "").strip()
        if suffix.startswith("$"):
            suffix = suffix[1:].strip()
        u = strip_math(suffix)
        if u and not re.fullmatch(r"(?:" + UNITS[qid] + r")" + UNIT_TAIL + r"|in total|altogether|in all", u, re.I):
            return None, "box", "nonterminal_or_wrong_unit"
        value, field = parse_quantity(qid, content), "box"
        if value is None:
            return None, field, "invalid_number_or_unit"
        # An earlier differing box is ambiguous unless explicitly superseded
        # by a final answer label; two explicit final claims still conflict.
        for old_start, old_end, old_content in boxes[:-1]:
            earlier = parse_quantity(qid, old_content)
            old_prefix = text[:old_start].rsplit("\n", 1)[-1]
            if earlier != value and (not LABEL.search(phrase) or LABEL.search(old_prefix)):
                return None, field, "conflicting_boxes"
    elif hashes:
        prefix = text[:hashes[0].start()]
        value, field = parse_quantity(qid, unframe(text[hashes[0].end():])), "hash"
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        value, field = plain_final(qid, lines[-1])
        prefix = "\n".join(lines[:-1])
    if value is None:
        return None, field, "unparsed"
    for line in re.split(r"\n|(?<=[.!?;])\s+", prefix):
        if LABEL.search(line):
            earlier, _ = plain_final(qid, line)
            if earlier is not None and earlier != value:
                return None, field, "conflicting_final_claims"
    return str(value), field, "parsed"


def score(row, completion, truncated=False):
    value, field, status = extract(row, completion, truncated)
    key = numeric(str(row["answer"]))
    if key is None:
        raise ValueError("invalid reference")
    matches = value is not None and Fraction(value) == key
    strict = score_gsm8k(completion, row["answer"], truncated)
    return dict(reward=int(matches), status=("correct" if matches else "wrong_value") if value is not None else status,
                field=field, value=value, strict_reward=strict["reward"], strict_status=strict["status"])


def install(mapping):
    overlap = set(mapping) & set(UNITS)
    if overlap:
        raise ValueError(f'Question metadata already installed: {sorted(overlap)}')
    for entry in mapping.values():
        if not re.fullmatch(entry['pattern'], entry['canonical'], re.I):
            raise ValueError('Canonical unit does not match its pattern')
    UNITS.update({qid: entry['pattern'] for qid, entry in mapping.items()})
    MONEY.update(qid for qid, entry in mapping.items() if entry['money'])


def check_fixtures(rows, mapping):
    checks = 0
    for r in rows:
        u = mapping[r['id']]
        num = r['answer']
        cases = [
            (rf'\boxed{{{num}}}', 1),
            (rf'\boxed{{{num} {u["canonical"]}}}', 1),
            (rf'\boxed{{{num} radians}}', 0),
            (rf'\boxed{{{num}}} radians', 0),
            (rf'\boxed{{\${num}}}', int(u['money'])),
            (rf'\boxed{{{num}}}', 0, True),
        ]
        for text, expected, *cap in cases:
            actual = score(r, text, truncated=bool(cap))['reward']
            if actual != expected:
                raise ValueError(f'Frozen scorer fixture failed: {r["id"]}, {text}, {actual}, {expected}')
            checks += 1
    return checks
