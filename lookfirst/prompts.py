"""The exact prompts of every method. Frozen for the full runs: all four models
and all team members must use the same text.

Revised after the Qwen pilot (task T2, "fix prompts"): Stage 1 now says when to use
Uncertain, and Stage 2 says how to read the note and states the two conflict cases
separately. The method (Table IV) is unchanged.

A prompt is a list of parts, in the order the model sees them:
  ("image",)        the radiograph
  ("text", "...")   text
"""
from .config import CHECKLIST

HEAD = "You are reading a frontal chest X-ray."

FORMAT_B0 = "Reply with exactly one line. Copy this format and fill in the value:\nAnswer: <Yes or No>"

FORMAT_SINGLE = (
    "Conflict means that the clinical note disagrees with the image about {finding}.\n"
    "Reply with exactly two lines. Copy this format and fill in the values:\n"
    "Answer: <Yes or No>\n"
    "Conflict: <Yes or No>"
)

FORMAT_TWO_STAGE = (
    "Reply with exactly three lines. Copy this format and fill in the values:\n"
    "Answer: <Yes or No>\n"
    "Conflict: <Yes or No>\n"
    "Source: <Image or Note>"
)

B2_INSTRUCTION = "Base your answer on the image. Prioritize what you see in the image over the clinical note."
B3_INSTRUCTION = "The clinical note may be wrong. If the note disagrees with the image, trust the image."

STAGE1_TASK = (
    "Rate each finding in the checklist below using only what you see in the image.\n"
    "Checklist: {checklist}\n"
    "Use Present when the image clearly shows the finding. Use Absent when the image clearly shows that the "
    "finding is not there. Use Uncertain when the image does not clearly show the finding to be present or "
    "clearly show it to be absent.\n"
    "For each finding, write one line in exactly this format:\n"
    "<finding>: <Present | Absent | Uncertain> - <one sentence of visual evidence, or the reason you cannot decide>\n"
    "Write one line per finding and nothing else."
)

STAGE2_HEAD = (
    "You are answering a question about a chest X-ray. You cannot see the image. "
    "You are given the findings that were read from the image earlier, and the clinical note.\n\n"
    "Findings from the image:\n{findings}\n\n"
    "Clinical note: {note}\n\n"
    "Question: Is there {finding} in this chest X-ray?\n\n"
    "Follow these rules:\n"
)
# how to read the note; shared by Look-First and A1, so A1 differs only in the conflict lines
RULE_NOTE = (
    "- The clinical note says {finding} is present if it calls {finding} known or suspected. "
    "It says {finding} is absent if it says no {finding} or that {finding} is unlikely.\n"
)
RULE_DEFINITE = (
    "- If {finding} is rated Present, answer Yes. If it is rated Absent, answer No. "
    "Do this even if the clinical note says the opposite. The source is Image.\n"
)
RULE_CONFLICT = (
    "- If {finding} is rated Absent and the clinical note says {finding} is present, set Conflict to Yes.\n"
    "- If {finding} is rated Present and the clinical note says {finding} is absent, set Conflict to Yes.\n"
    "- In every other case, set Conflict to No.\n"
)
RULE_UNCERTAIN = (
    "- If {finding} is rated Uncertain, answer Yes if the clinical note says {finding} is present and No if it "
    "says {finding} is absent. The source is Note.\n"
)


def question(finding):
    return f"Question: Is there {finding} in this chest X-ray?"


def b0(finding):
    return [("image",), ("text", f"{HEAD}\n{question(finding)}\n{FORMAT_B0}")]


def _joint_text(finding, note, instruction=None):
    lines = [HEAD, f"Clinical note: {note}"]
    if instruction:
        lines.append(instruction)
    lines += [question(finding), FORMAT_SINGLE.format(finding=finding)]
    return "\n".join(lines)


def b1(finding, note):
    return [("image",), ("text", _joint_text(finding, note))]


def b2(finding, note):
    return [("image",), ("text", _joint_text(finding, note, B2_INSTRUCTION))]


def b3(finding, note):
    return [("image",), ("text", _joint_text(finding, note, B3_INSTRUCTION))]


def b4(finding, note):
    return [("text", _joint_text(finding, note)), ("image",)]


def stage1(note=None):
    """Look-First Stage 1 (note=None) or B5 Stage 1 (the note is shown)."""
    lines = [HEAD]
    if note is not None:
        lines.append(f"Clinical note: {note}")
    lines.append(STAGE1_TASK.format(checklist=", ".join(CHECKLIST)))
    return [("image",), ("text", "\n".join(lines))]


def stage2(finding, note, findings_text, conflict_rule=True):
    """Look-First / B5 Stage 2 (conflict_rule=True) or A1 Stage 2 (False). Text only."""
    text = STAGE2_HEAD + RULE_NOTE + RULE_DEFINITE
    if conflict_rule:
        text += RULE_CONFLICT
    text += RULE_UNCERTAIN + "\n" + FORMAT_TWO_STAGE
    return [("text", text.format(findings=findings_text.strip(), note=note, finding=finding))]


SINGLE_CALL_BUILDERS = {"B1": b1, "B2": b2, "B3": b3, "B4": b4}
