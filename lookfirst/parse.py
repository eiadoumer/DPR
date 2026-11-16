"""Read the fixed reply formats. Anything that cannot be read is None (counted as invalid)."""
import re

_YESNO = {"yes": 1, "no": 0}


def _field(text, name, options, position):
    """The labelled field ("Answer: Yes"); if the label is missing, the bare value on that line."""
    choice = "|".join(options)
    m = re.search(rf"{name}\s*:\s*[*<]*\s*({choice})\b", text or "", flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    lines = [line.strip(" *<>.") for line in (text or "").splitlines() if line.strip()]
    if position < len(lines) and re.fullmatch(choice, lines[position], flags=re.IGNORECASE):
        return lines[position].lower()
    return None


def parse_answer(text):
    """-> dict(answer 1/0/None, conflict 1/0/None, source 'image'/'note'/None)."""
    return {
        "answer": _YESNO.get(_field(text, "Answer", ["yes", "no"], 0)),
        "conflict": _YESNO.get(_field(text, "Conflict", ["yes", "no"], 1)),
        "source": _field(text, "Source", ["image", "note"], 2),
    }


def parse_rating(stage1_text, finding):
    """Stage 1 rating of one finding: 'present', 'absent', 'uncertain' or None."""
    pattern = rf"{re.escape(finding)}\**\s*:\s*[*<]*\s*(present|absent|uncertain)\b"
    m = re.search(pattern, stage1_text or "", flags=re.IGNORECASE)
    return m.group(1).lower() if m else None
