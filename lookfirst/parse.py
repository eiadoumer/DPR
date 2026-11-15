"""Read the fixed reply formats. Anything that cannot be read is None (counted as invalid)."""
import re

_YESNO = {"yes": 1, "no": 0}


def _field(text, name, options):
    m = re.search(rf"{name}\s*:\s*\**\s*({'|'.join(options)})\b", text or "", flags=re.IGNORECASE)
    return m.group(1).lower() if m else None


def parse_answer(text):
    """-> dict(answer 1/0/None, conflict 1/0/None, source 'image'/'note'/None)."""
    answer = _field(text, "Answer", ["yes", "no"])
    conflict = _field(text, "Conflict", ["yes", "no"])
    return {
        "answer": _YESNO.get(answer),
        "conflict": _YESNO.get(conflict),
        "source": _field(text, "Source", ["image", "note"]),
    }


def parse_rating(stage1_text, finding):
    """Stage 1 rating of one finding: 'present', 'absent', 'uncertain' or None."""
    pattern = rf"{re.escape(finding)}\**\s*:\s*\**\s*(present|absent|uncertain)\b"
    m = re.search(pattern, stage1_text or "", flags=re.IGNORECASE)
    return m.group(1).lower() if m else None
