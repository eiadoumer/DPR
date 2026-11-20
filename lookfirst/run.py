"""Run every method for one model and save each reply.

Output folder:
  generations.jsonl  one line per model call (raw reply and parsed fields)
  run_info.json      model, settings, versions, timing (rewritten after every method and at the end)

The run can be stopped and restarted: calls already in generations.jsonl are skipped. Replies of a
different model in the same file stop the run.
"""
import argparse
import json
import os
import time

import pandas as pd

from . import prompts
from .config import (CONDITIONS, MAX_NEW_TOKENS_ANSWER, MAX_NEW_TOKENS_STAGE1, METHODS, MODELS,
                     SINGLE_CALL, STYLES, TWO_STAGE)
from .parse import parse_rating


class Store:
    """Append-only record file, keyed by call. Survives a crash in the middle of a write."""

    def __init__(self, path, model_key):
        self.path, self.model_key, self.done = path, model_key, {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            kept = []
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if i == len(lines) - 1:      # half-written last line of a killed session
                        print("dropping an unfinished last record", flush=True)
                        continue
                    raise
                if rec.get("model", model_key) != model_key:
                    raise ValueError(f"{path} holds replies of model {rec.get('model')}, not {model_key}")
                if rec["key"] not in self.done:
                    self.done[rec["key"]] = rec
                    kept.append(line)
            with open(path, "w", encoding="utf-8") as fh:   # clean copy: no duplicates, ends with a newline
                fh.writelines(line + "\n" for line in kept)
        self.fh = open(path, "a", encoding="utf-8")

    def get(self, key):
        return self.done.get(key)

    def add(self, rec):
        self.done[rec["key"]] = rec
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()


def write_info(model, store, out_dir, n_cases, commit):
    recs = store.done.values()
    info = {
        "model_key": model.key,
        "model": model.spec["name"],
        "hf_id": model.spec["hf_id"],
        "group": model.spec["group"],
        "dtype": model.spec["dtype"],
        "n_cases": n_cases,
        "methods": sorted({r["method"] for r in recs if r["stage"] == "answer"} |
                          ({"B0"} if any(r["method"] == "B0" for r in recs) else set())),
        "total_calls": len(store.done),
        "seconds_total": round(sum(r.get("seconds", 0) for r in recs)),   # model-call time, all sessions
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": commit,
        **getattr(model, "describe", lambda: {})(),
    }
    json.dump(info, open(os.path.join(out_dir, "run_info.json"), "w"), indent=2)
    return info


def run(model, cases, out_dir, image_dir=None, methods=METHODS, mock=False, commit="unknown"):
    os.makedirs(out_dir, exist_ok=True)
    store = Store(os.path.join(out_dir, "generations.jsonl"), model.key)
    started, calls = time.time(), 0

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
            rec = dict(key=key, case_id=case["case_id"], model=model.key, reply=reply,
                       seconds=round(time.time() - t0, 2), **meta)
            store.add(rec)
            calls += 1
            if calls % 25 == 0:
                print(f"  {calls} new calls, {time.time() - started:.0f} s", flush=True)
        return rec

    rows = [c for _, c in cases.iterrows()]
    note_variants = [(c, s) for c in CONDITIONS for s in STYLES]
    try:
        if "B0" in methods:
            print("B0", flush=True)
            for case in rows:
                call(f"B0|{case['case_id']}", prompts.b0(case["finding"]), case, MAX_NEW_TOKENS_ANSWER,
                     dict(method="B0", stage="answer", cond="none", style="none"))
            write_info(model, store, out_dir, len(rows), commit)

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
            write_info(model, store, out_dir, len(rows), commit)

        if "LF" in methods or "A1" in methods:
            print("Look-First Stage 1 (once per radiograph, shared by LF and A1)", flush=True)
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
            write_info(model, store, out_dir, len(rows), commit)
    finally:
        info = write_info(model, store, out_dir, len(rows), commit)
    print(f"done: {len(store.done)} calls in {out_dir} ({calls} new this session)")
    return info


def parse_methods(text):
    names = [m.strip().upper() for m in text.split(",") if m.strip()]
    unknown = [m for m in names if m not in METHODS]
    if unknown or not names:
        raise SystemExit(f"unknown method(s) {unknown or text!r}; choose from {','.join(METHODS)}")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["mock"])
    ap.add_argument("--cases", default="cases.csv")
    ap.add_argument("--images", default=None, help="folder with the image files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--commit", default="unknown", help="code version, recorded in run_info.json")
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="override the precision in config.py; recorded in run_info.json")
    args = ap.parse_args()
    methods = parse_methods(args.methods)
    cases = pd.read_csv(args.cases)
    if args.model == "mock":
        from .models import MockModel
        model = MockModel(cases)
    else:
        from .models import HFModel
        model = HFModel(args.model, dtype=args.dtype)
    run(model, cases, args.out, args.images, methods, mock=args.model == "mock", commit=args.commit)


if __name__ == "__main__":
    main()
