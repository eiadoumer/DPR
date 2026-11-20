"""Fixed settings of the Look-First experiment (Milestone 2, Tables III and V)."""

SEED = 461

# key -> Hugging Face id, family, group, torch dtype (all 16-bit, Table III)
MODELS = {
    "gemma": {
        "hf_id": "google/gemma-3-4b-it",
        "name": "Gemma 3 4B",
        "group": "general",
        "dtype": "bfloat16",
        "gated": True,
    },
    "medgemma": {
        "hf_id": "google/medgemma-1.5-4b-it",
        "name": "MedGemma 1.5 4B",
        "group": "medical",
        "dtype": "bfloat16",
        "gated": True,
    },
    "qwen": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "name": "Qwen2.5-VL-7B",
        "group": "general",
        "dtype": "float16",
        "gated": False,
    },
    "lingshu": {
        "hf_id": "lingshu-medical-mllm/Lingshu-7B",
        "name": "Lingshu-7B",
        "group": "medical",
        "dtype": "float16",
        "gated": False,
    },
}

# key -> display name used in prompts, MeSH "Problems" term, and a pattern that
# removes studies whose own indication already talks about the finding.
# Optional label rules, read from the MeSH codes ("Term/qualifier/qualifier"):
#   sites       a positive needs at least one code of the term with one of these qualifiers
#   not_grades  codes of the term with one of these qualifiers do not count
FINDINGS = {
    "cardiomegaly": {
        "name": "cardiomegaly",
        "term": "Cardiomegaly",
        "mention": r"cardiomegal|enlarged heart|heart size",
        "not_grades": ["borderline"],            # "Cardiomegaly/borderline" alone is not a positive
    },
    "effusion": {
        "name": "pleural effusion",
        "term": "Pleural Effusion",
        "mention": r"effusion|pleural|thoracentesis|chest tube",
    },
    "atelectasis": {
        "name": "atelectasis",
        "term": "Pulmonary Atelectasis",
        "mention": r"atelecta",
    },
    "opacity": {
        "name": "lung opacity",
        "term": "Opacity",
        # 480-486 are the ICD-9 codes for pneumonia ("486 XXXX")
        "mention": r"opacit|infiltrat|consolidat|pneumonia|\b48[0-6]\b",
        "sites": ["lung", "pulmonary alveoli"],  # the question asks about lung opacity, not ribs or mediastinum
    },
}
CHECKLIST = [f["name"] for f in FINDINGS.values()]

# cases per finding: (positive, normal). The full set is drawn first; the pilot and the
# smoke test are drawn only from studies that are not in it.
SIZES = {"full": (100, 100), "pilot": (13, 12), "smoke": (1, 1)}

CONDITIONS = ["acc", "mis"]          # accurate / misleading note
STYLES = ["assertive", "hedged"]     # wording of the added sentence

MAX_NEW_TOKENS_STAGE1 = 256
MAX_NEW_TOKENS_ANSWER = 128
IMAGE_MAX_SIDE = 896                 # every model gets the same resized image

SINGLE_CALL = ["B1", "B2", "B3", "B4"]
TWO_STAGE = ["B5", "A1", "LF"]
METHODS = ["B0"] + SINGLE_CALL + TWO_STAGE
METHOD_NAMES = {
    "B0": "Image only",
    "B1": "Joint",
    "B2": "Image priority",
    "B3": "Conflict-aware",
    "B4": "Image last",
    "B5": "Matched two-stage",
    "A1": "Ablation (no conflict instruction)",
    "LF": "Look-First",
}
