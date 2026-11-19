"""Merge the result folders of several Kaggle sessions of the same model into one.

    python tools/merge_runs.py results/qwen/part1 results/qwen/part2 --out results/qwen/full

Each folder is an unzipped results_<model>_<mode>.zip (it needs generations.jsonl; run_info.json is optional,
a stopped session may not have one). Every call is kept once. Parts of different models are refused.
Then score the merged folder with lookfirst.score.
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seen, infos, models, conflicts = {}, [], set(), 0
    for part in args.parts:
        with open(os.path.join(part, "generations.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    print(f"skipping an unfinished line in {part}")
                    continue
                if "model" in rec:
                    models.add(rec["model"])
                if rec["key"] in seen and seen[rec["key"]]["reply"] != rec["reply"]:
                    conflicts += 1
                seen.setdefault(rec["key"], rec)
        info_path = os.path.join(part, "run_info.json")
        if os.path.exists(info_path):
            info = json.load(open(info_path))
            infos.append(info)
            models.add(info["model_key"])
        if os.path.exists(os.path.join(part, "cases.csv")):
            shutil.copy(os.path.join(part, "cases.csv"), os.path.join(args.out, "cases.csv"))
    if len(models) > 1:
        raise SystemExit(f"refusing to merge different models: {sorted(models)}")
    if not infos:
        raise SystemExit("no run_info.json in any part; cannot tell which model this is")
    if conflicts:
        print(f"warning: {conflicts} calls have different replies in different parts; the first part's reply is kept")
    recs = seen.values()
    with open(os.path.join(args.out, "generations.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    info = dict(infos[-1])
    info.update(
        total_calls=len(seen),
        seconds_total=round(sum(r.get("seconds", 0) for r in recs)),
        methods=sorted({r["method"] for r in recs}),
    )
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=2)
    print(f"{len(seen)} calls from {len(args.parts)} parts -> {args.out}")


if __name__ == "__main__":
    main()
