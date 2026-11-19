"""Read the fixed reply formats. Anything that cannot be read is None (counted as invalid).

Rules, in order:
1. A labelled line ("Answer: No", "**Conflict:** yes", "- Source: Image") is read from the start of a line.
   The value must start with exactly one allowed option. An echoed template such as "Answer: <Yes or No>",
   "Answer: Yes/No" or "Source: Image and Note" is unreadable. If the label appears on several lines, the
   readable values must agree.
2. Only if a field's label is missing everywhere: when the reply has exactly as many non-empty lines as
   the method asks for, a line that is nothing but the value is accepted ("No" or "No\\nYes").
"""
import re

_YESNO = {"yes": 1, "no": 0}
_SOURCES = {"image": "image", "clinical note": "note", "the note": "note", "notes": "note", "note": "note"}
_RATINGS = {"present": "present", "absent": "absent", "uncertain": "uncertain"}
_STRIP = " \t*<>\"'`[]()"
_LINE = r"(?mi)^[\s\-*#>\d.]*{label}\W*?:[ \t]*(.*)$"


def _value(raw, options):
    """Map a raw value to one option; None if missing, a template echo or a choice of several."""
    v = raw.strip(_STRIP).lower()
    for word in sorted(options, key=len, reverse=True):
        m = re.match(rf"{re.escape(word)}\b(.*)$", v)
        if m:
            if re.match(r"\s*(or\b|and\b|&|/|\||\+)", m.group(1)):   # "Yes or No", "Image and Note"
                return None
            return options[word]
    return None


def _agree(values):
    readable = {v for v in values if v is not None}
    return readable.pop() if len(readable) == 1 else None


def _labelled(text, label, options):
    """(value, label_present)."""
    values = [_value(m.group(1), options) for m in re.finditer(_LINE.format(label=label), text or "")]
    return _agree(values), bool(values)


def parse_answer(text, n_lines=None):
    """-> dict(answer 1/0/None, conflict 1/0/None, source 'image'/'note'/None).

    n_lines is the number of lines the method asks for (1 for B0, 2 for B1-B4, 3 for two-stage
    methods); it turns on the bare-value fallback (rule 2).
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    out = {}
    for field, label, options, pos in (("answer", "Answer", _YESNO, 0), ("conflict", "Conflict", _YESNO, 1),
                                       ("source", "Source", _SOURCES, 2)):
        value, has_label = _labelled(text, label, options)
        if not has_label and n_lines is not None and len(lines) == n_lines and pos < n_lines:
            bare = lines[pos].strip(_STRIP + ".").lower()
            value = options.get(bare)                  # the whole line must be the value
        out[field] = value
    return out


def parse_rating(stage1_text, finding):
    """Stage 1 rating of one finding: 'present', 'absent', 'uncertain' or None.

    Read only from a line that starts with the finding name; lines that disagree make it None.
    The evidence sentence after the rating is ignored.
    """
    values = []
    for m in re.finditer(_LINE.format(label=re.escape(finding)), stage1_text or ""):
        v = m.group(1).strip(_STRIP).lower()
        r = re.match(r"(present|absent|uncertain)\b(\s*(?:or\b|/|\|))?", v)
        values.append(r.group(1) if r and not r.group(2) else None)
    return _agree(values)
