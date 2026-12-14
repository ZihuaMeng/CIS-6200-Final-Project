"""Exact numeric conversion and the auxiliary strict GSM8K score."""
from fractions import Fraction
import re


INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
DECIMAL = rf"[+-]?(?:{INTEGER}(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{{1,3}})?"
NUMBER = rf"(?:{DECIMAL})(?:\s*/\s*(?:{DECIMAL}))?"


def numeric(raw):
    raw = raw.strip()
    if len(raw) > 160 or re.fullmatch(NUMBER, raw) is None:
        return None
    pieces = [x.strip().replace(',', '') for x in raw.split('/')]
    if any('e' in x.lower() and abs(int(x.lower().split('e')[1])) > 100 for x in pieces):
        return None
    try:
        v = Fraction(pieces[0])
        return v / Fraction(pieces[1]) if len(pieces) == 2 else v
    except (ZeroDivisionError, ValueError, OverflowError):
        return None


BOX = re.compile(r'\\boxed\b')
HASH = re.compile(r'(?m)^[ \t]*####[ \t]+(?=[+.\-0-9])')
PRIOR_FIELD = re.compile(r'(?im)^\s*(?:(?:thus|so|therefore)[,:]?\s*)?(?:the\s+)?final\s+answer\s*(?:is|equals|:)\s*:?\s*\$?\s*(' + NUMBER + r')\s*[.!]?\s*$')


def _field(text, allow_hash):
    """Only one explicit terminal container. Ambiguity fails before seeing the key."""
    boxes, hashes = list(BOX.finditer(text)), list(HASH.finditer(text))
    if len(boxes) + len(hashes) != 1:
        return None, None, 'missing_field' if not boxes and not hashes else 'multiple_fields'
    if hashes:
        match = hashes[0]
        if not allow_hash:
            return None, None, 'wrong_field'
        return text[match.end():].strip(), 'hash', 'ok'

    mark = boxes[0]
    line_start = text.rfind('\n', 0, mark.start()) + 1
    prefix = text[line_start:mark.start()].strip()
    # Accept standalone math delimiters or a neutral final label on that line.
    plain_prefix = re.sub(r'(?:\\\[|\\\(|\$|\*\*)', '', prefix).strip()
    if plain_prefix and not re.fullmatch(r'(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*:?', plain_prefix, re.I):
        return None, 'box', 'nonstandalone_field'
    rest = text[mark.end():].lstrip()
    if not rest.startswith('{'):
        return None, 'box', 'malformed_field'
    depth = 1
    for i in range(1, len(rest)):
        if rest[i] == '{':
            depth += 1
        elif rest[i] == '}':
            depth -= 1
        if depth == 0:
            suffix = rest[i + 1:].strip()
            if not re.fullmatch(r'(?:\s|\\\]|\\\)|\$|\*\*|\.)*', suffix):
                return None, 'box', 'nonterminal_field'
            return rest[1:i].strip(), 'box', 'ok'
    return None, 'box', 'malformed_field'


def _record(status, field=None, value=None, reward=0):
    return dict(reward=int(reward), status=status, field=field, value=value)


def score_gsm8k(text, answer, truncated=False):
    if truncated:
        return _record('length_cap')
    raw, field, why = _field(text, True)
    if why != 'ok':
        return _record(why, field)
    if len(raw) > 160:
        return _record('invalid_number', field)
    raw = raw.replace('−', '-')
    raw = re.sub(r'\\(?:frac|dfrac|tfrac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}', r'\1/\2', raw)
    value = numeric(raw)
    if value is None:
        return _record('invalid_number', field)
    # Two explicit incompatible final claims fail even when one has the right value.
    if any(numeric(m[1]) != value for m in PRIOR_FIELD.finditer(text)):
        return _record('conflicting_final_claims', field)
    key = numeric(str(answer))
    if key is None:
        raise ValueError('invalid reference')
    return _record('correct' if value == key else 'wrong_value', field, str(value), value == key)
