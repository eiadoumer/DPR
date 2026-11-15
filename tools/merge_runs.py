"""Merge the result folders of several Kaggle sessions of the same model into one.

    python tools/merge_runs.py results/qwen/part1 results/qwen/part2 --out results/qwen/full

Each folder is an unzipped results_<model>_<mode>.zip. Repeated calls are kept once.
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
    seen, info, seconds, methods = {}, None, 0, []
    for part in args.parts:
        with open(os.path.join(part, "generations.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                seen.setdefault(rec["key"], line)
        part_info = json.load(open(os.path.join(part, "run_info.json")))
        seconds += part_info.get("seconds_this_session", 0)
        methods += [m for m in part_info["methods"] if m not in methods]
        info = part_info
        if os.path.exists(os.path.join(part, "cases.csv")):
            shutil.copy(os.path.join(part, "cases.csv"), os.path.join(args.out, "cases.csv"))
    with open(os.path.join(args.out, "generations.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(seen.values())
    info.update(total_calls=len(seen), seconds_total=seconds, methods=methods)
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=2)
    print(f"{len(seen)} calls from {len(args.parts)} parts -> {args.out}")


if __name__ == "__main__":
    main()
