"""Run every method for one model and save each reply.

Output folder:
  generations.jsonl  one line per model call (raw reply and parsed fields)
  run_info.json      model, settings, timing

The run can be stopped and restarted: calls already in generations.jsonl are skipped.
"""
import argparse
import json
import os
import time

import pandas as pd

from . import prompts
from .config import (CONDITIONS, MAX_NEW_TOKENS_ANSWER, MAX_NEW_TOKENS_STAGE1, METHODS, MODELS,
                     SINGLE_CALL, STYLES, TWO_STAGE)
from .parse import parse_answer, parse_rating


class Store:
    def __init__(self, path):
        self.path = path
        self.done = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    self.done[rec["key"]] = rec
        self.fh = open(path, "a", encoding="utf-8")

    def get(self, key):
        return self.done.get(key)

    def add(self, rec):
        self.done[rec["key"]] = rec
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()


def run(model, cases, out_dir, image_dir=None, methods=METHODS, mock=False):
    os.makedirs(out_dir, exist_ok=True)
    store = Store(os.path.join(out_dir, "generations.jsonl"))
    started = time.time()
    calls = 0

    def image_of(case):
        if mock:
            return case["image_file"]
        from .models import load_image
        return load_image(os.path.join(image_dir, case["image_file"]))

    def call(key, parts, case, max_new_tokens, meta, needs_image=True):
        nonlocal calls
        rec = store.get(key)
        if rec is None:
            image = image_of(case) if needs_image else None
            t0 = time.time()
            reply = model.generate(parts, image=image, max_new_tokens=max_new_tokens)
            rec = dict(key=key, case_id=case["case_id"], reply=reply, seconds=round(time.time() - t0, 2), **meta)
            store.add(rec)
            calls += 1
            if calls % 25 == 0:
                print(f"  {calls} new calls, {time.time() - started:.0f} s", flush=True)
        return rec

    rows = [c for _, c in cases.iterrows()]
    note_variants = [(c, s) for c in CONDITIONS for s in STYLES]

    if "B0" in methods:
        print("B0", flush=True)
        for case in rows:
            call(f"B0|{case['case_id']}", prompts.b0(case["finding"]), case, MAX_NEW_TOKENS_ANSWER,
                 dict(method="B0", stage="answer", cond="none", style="none"))

    for m in SINGLE_CALL:
        if m not in methods:
            continue
        print(m, flush=True)
        for case in rows:
            for cond, style in note_variants:
                note = case[f"note_{cond}_{style}"]
                call(f"{m}|{case['case_id']}|{cond}|{style}",
                     prompts.SINGLE_CALL_BUILDERS[m](case["finding"], note), case, MAX_NEW_TOKENS_ANSWER,
                     dict(method=m, stage="answer", cond=cond, style=style))

    if "LF" in methods or "A1" in methods:
        print("Look-First Stage 1 (once per radiograph)", flush=True)
        for case in rows:
            call(f"S1|{case['image_file']}", prompts.stage1(), case, MAX_NEW_TOKENS_STAGE1,
                 dict(method="LF", stage="stage1", cond="none", style="none"))

    for m in TWO_STAGE:
        if m not in methods:
            continue
        print(m, flush=True)
        for case in rows:
            for cond, style in note_variants:
                note = case[f"note_{cond}_{style}"]
                if m == "B5":  # Stage 1 also sees the note
                    s1 = call(f"B5S1|{case['image_file']}|{note}", prompts.stage1(note), case,
                              MAX_NEW_TOKENS_STAGE1, dict(method="B5", stage="stage1", cond=cond, style=style))
                else:
                    s1 = store.get(f"S1|{case['image_file']}")
                parts = prompts.stage2(case["finding"], note, s1["reply"], conflict_rule=(m != "A1"))
                call(f"{m}|{case['case_id']}|{cond}|{style}", parts, case, MAX_NEW_TOKENS_ANSWER,
                     dict(method=m, stage="answer", cond=cond, style=style,
                          rating=parse_rating(s1["reply"], case["finding"])),
                     needs_image=False)

    info = {
        "model_key": model.key,
        "model": model.spec["name"],
        "hf_id": model.spec["hf_id"],
        "group": model.spec["group"],
        "dtype": model.spec["dtype"],
        "n_cases": len(rows),
        "methods": list(methods),
        "total_calls": len(store.done),
        "new_calls_this_session": calls,
        "seconds_this_session": round(time.time() - started),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    info_path = os.path.join(out_dir, "run_info.json")
    if os.path.exists(info_path):  # keep the total time over restarts
        old = json.load(open(info_path))
        info["seconds_total"] = old.get("seconds_total", 0) + info["seconds_this_session"]
    else:
        info["seconds_total"] = info["seconds_this_session"]
    json.dump(info, open(info_path, "w"), indent=2)
    print(f"done: {len(store.done)} calls in {out_dir}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["mock"])
    ap.add_argument("--cases", default="cases.csv")
    ap.add_argument("--images", default=None, help="folder with the image files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()
    cases = pd.read_csv(args.cases)
    if args.model == "mock":
        from .models import MockModel
        model = MockModel(cases)
    else:
        from .models import HFModel
        model = HFModel(args.model)
    run(model, cases, args.out, args.images, args.methods.split(","), mock=args.model == "mock")


if __name__ == "__main__":
    main()
