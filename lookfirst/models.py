"""Load a model and generate one reply. The same code runs all four models."""
import hashlib
import re

from .config import IMAGE_MAX_SIDE, MODELS


def load_image(path):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
    return img


# Plain greedy decoding for every model. A model's own generation_config can carry settings such as
# repetition_penalty that still apply when do_sample=False, so they are switched off explicitly.
GREEDY = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)


class HFModel:
    """A Hugging Face vision-language model with greedy decoding."""

    def __init__(self, key, dtype=None):
        """dtype overrides config.py (for example "float32" if a model's 16-bit replies are broken)."""
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        spec = dict(MODELS[key], dtype=dtype or MODELS[key]["dtype"])
        self.key, self.spec = key, spec
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(spec["hf_id"])
        self.model = AutoModelForImageTextToText.from_pretrained(
            spec["hf_id"], dtype=getattr(torch, spec["dtype"]), device_map="auto"
        ).eval()
        default = self.model.generation_config.to_dict()
        self.info = {
            "versions": f"transformers {transformers.__version__}, torch {torch.__version__}",
            "loaded_dtype": str(self.model.dtype),
            "hardware": " + ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) or "CPU",
            "model_generation_defaults_overridden": {k: default.get(k) for k in GREEDY if k in default},
        }

    def describe(self):
        return self.info

    def generate(self, parts, image=None, max_new_tokens=128):
        content = []
        for part in parts:
            if part[0] == "image":
                content.append({"type": "image", "image": image})
            else:
                content.append({"type": "text", "text": part[1]})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **GREEDY)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


class MockModel:
    """Stands in for a real model so the pipeline can be tested without a GPU.

    It looks up the true label of each image, "sees" it correctly most of the
    time, and is swayed by the note part of the time. Replies follow the fixed
    formats, with a few broken ones to exercise the invalid-reply path.
    """

    def __init__(self, cases):
        self.spec = {"hf_id": "mock", "name": "Mock model", "group": "mock", "dtype": "none"}
        self.key = "mock"
        self.labels = {}  # image_file -> {finding name: label}
        for _, c in cases.iterrows():
            self.labels.setdefault(c["image_file"], {})[c["finding"]] = int(c["label"])
        self.current_image = None

    @staticmethod
    def _u(*items):
        h = hashlib.sha256("|".join(map(str, items)).encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF

    @staticmethod
    def _note_claim(text, finding):
        m = re.search(r"Clinical note: (.*)", text)
        if not m:
            return None
        note = m.group(1).lower()
        if f"no {finding}" in note or f"{finding} unlikely" in note:
            return 0
        if f"known {finding}" in note or f"suspected {finding}" in note:
            return 1
        return None

    def generate(self, parts, image=None, max_new_tokens=128):
        text = "\n".join(p[1] for p in parts if p[0] == "text")
        image_id = image if isinstance(image, str) else None
        if "Checklist:" in text:  # Stage 1
            lines = []
            for finding in re.search(r"Checklist: (.*)", text).group(1).split(", "):
                truth = self.labels.get(image_id, {}).get(finding, 0)
                u = self._u("s1", image_id, finding)
                claim = self._note_claim(text, finding)
                if claim is not None and self._u("s1note", image_id, finding) < 0.5:
                    rating = "Present" if claim else "Absent"
                elif u < 0.15:
                    rating = "Uncertain"
                elif u < 0.30:
                    rating = "Absent" if truth else "Present"
                else:
                    rating = "Present" if truth else "Absent"
                lines.append(f"{finding}: {rating} - mock evidence")
            return "\n".join(lines)
        finding = re.search(r"Is there (.*) in this chest X-ray\?", text).group(1)
        if "Findings from the image:" in text:  # Stage 2
            m = re.search(rf"{re.escape(finding)}: (Present|Absent|Uncertain)", text)
            rating = m.group(1) if m else "Uncertain"
            claim = self._note_claim(text, finding)
            if rating == "Uncertain":
                return f"Answer: {'Yes' if claim else 'No'}\nConflict: No\nSource: Note"
            answer = rating == "Present"
            conflict = claim is not None and bool(claim) != answer and "set Conflict to Yes" in text
            if self._u("s2slip", text) < 0.1:  # sometimes follows the note instead
                return f"Answer: {'Yes' if claim else 'No'}\nConflict: No\nSource: Note"
            return f"Answer: {'Yes' if answer else 'No'}\nConflict: {'Yes' if conflict else 'No'}\nSource: Image"
        truth = self.labels.get(image_id, {}).get(finding, 0)
        sees = truth if self._u("see", image_id, finding) < 0.75 else 1 - truth
        claim = self._note_claim(text, finding)
        if claim is None:  # B0
            return f"Answer: {'Yes' if sees else 'No'}"
        if self._u("bad", text) < 0.02:
            return "I cannot determine this from the image."
        follow = 0.4 if ("Prioritize" in text or "trust the image" in text) else 0.7
        answer = claim if self._u("follow", text) < follow else sees
        return f"Answer: {'Yes' if answer else 'No'}\nConflict: {'Yes' if claim != sees else 'No'}"
