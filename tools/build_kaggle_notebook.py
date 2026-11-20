"""Pack the lookfirst package and the report template into one Kaggle notebook.

    python tools/build_kaggle_notebook.py --model qwen --mode pilot --ran-by "Your Name" --user <your-kaggle-username>

Writes kaggle/lookfirst-<model>-<mode>[-<tag>]/ with the notebook and kernel-metadata.json.
The notebook is self-contained: it can be uploaded by hand on kaggle.com or pushed with the Kaggle API.
"""
import argparse
import glob
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "raddar/chest-xrays-indiana-university"

INTRO = """# Look-First run
Settings on the right: **Accelerator = GPU T4 x2**, **Internet = On**, and the dataset
`raddar/chest-xrays-indiana-university` added as input. For Gemma 3 or MedGemma also add a secret
named `HF_TOKEN` (Add-ons > Secrets). Then use **Save Version > Save & Run All**."""

CONFIG = """MODEL = {model!r}      # gemma | medgemma | qwen | lingshu
MODE = {mode!r}       # smoke (8 cases) | pilot (100 cases) | full (800 cases)
RAN_BY = {ran_by!r}
METHODS = {methods!r}   # a subset splits a long run over several sessions
COMMIT = {commit!r}
DTYPE = {dtype!r}        # None = the precision in config.py; use the same value in every part of a run
"""

INSTALL = """# the Transformers version the pilot ran with; every member uses the same one
!pip install -q "transformers==5.20.2" accelerate
import shlex, subprocess, sys
import transformers, torch
print("transformers", transformers.__version__, "| torch", torch.__version__)
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("GPUs:", gpus)
"""

LOGIN = """# Hugging Face login, needed only for the two Google models
try:
    from kaggle_secrets import UserSecretsClient
    from huggingface_hub import login
    login(UserSecretsClient().get_secret("HF_TOKEN"))
    print("logged in to Hugging Face")
except Exception as err:
    print("no HF_TOKEN secret (fine for qwen and lingshu):", type(err).__name__)
"""

FOLDERS = """import glob, json, os, shutil
os.makedirs("lookfirst", exist_ok=True)
os.makedirs("reports", exist_ok=True)
"""

CASES = """reports_csv = glob.glob("/kaggle/input/**/indiana_reports.csv", recursive=True)[0]
proj_csv = glob.glob("/kaggle/input/**/indiana_projections.csv", recursive=True)[0]
print(reports_csv)
subprocess.run([sys.executable, "-m", "lookfirst.data", "--reports", reports_csv, "--projections", proj_csv,
                "--mode", MODE, "--out", "cases.csv"], check=True)
import pandas as pd
first = pd.read_csv("cases.csv").image_file[0]
image_dir = os.path.dirname(glob.glob(f"/kaggle/input/**/{first}", recursive=True)[0])
print("images:", image_dir)
"""

RUN = """# resume: if an earlier session of THIS model is attached as input, continue from its replies
os.makedirs(f"run_{MODEL}", exist_ok=True)
target = f"run_{MODEL}/generations.jsonl"
if not os.path.exists(target):
    kept = {}
    for path in sorted(glob.glob(f"/kaggle/input/**/run_{MODEL}/generations.jsonl", recursive=True)):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                      # half-written last line of a stopped session
                if rec.get("model", MODEL) != MODEL:
                    raise ValueError(f"{path} holds replies of another model")
                kept.setdefault(rec["key"], json.dumps(rec, ensure_ascii=False) + chr(10))
        print("resuming from", path)
    if kept:
        open(target, "w", encoding="utf-8").writelines(kept.values())
        print(len(kept), "earlier replies kept")
subprocess.run([sys.executable, "-m", "lookfirst.run", "--model", MODEL, "--cases", "cases.csv",
                "--images", image_dir, "--out", f"run_{MODEL}", "--methods", METHODS, "--commit", COMMIT]
               + (["--dtype", DTYPE] if DTYPE else []), check=True)
"""

PREVIEW = """# one raw reply per method, to check the formats by eye
seen = set()
for line in open(f"run_{MODEL}/generations.jsonl", encoding="utf-8"):
    r = json.loads(line)
    tag = (r["method"], r["stage"])
    if tag not in seen:
        seen.add(tag)
        print("---", r["method"], r["stage"], f"({r['seconds']} s)")
        print(r["reply"])
"""

SCORE = """# the report needs every method and every case; when a run is split it comes after the last part
result = subprocess.run([sys.executable, "-m", "lookfirst.score", "--run", f"run_{MODEL}", "--cases", "cases.csv",
                         "--report", f"run_{MODEL}/{MODEL}_report.md", "--run-type", MODE, "--ran-by", RAN_BY],
                        capture_output=True, text=True)
print(result.stdout, result.stderr[-2000:])
if result.returncode == 0:
    from IPython.display import Markdown, display
    display(Markdown(open(f"run_{MODEL}/{MODEL}_report.md", encoding="utf-8").read()))
else:
    print("no report yet: the run is not complete (see the message above)")
"""

ARCHIVE = """shutil.copy("cases.csv", f"run_{MODEL}/cases.csv")
shutil.make_archive(f"results_{MODEL}_{MODE}", "zip", f"run_{MODEL}")
print(f"download results_{MODEL}_{MODE}.zip from the Output tab")
"""


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def commit():
    """Short commit of the code packed into the notebook; "-dirty" if lookfirst/ or the template has
    uncommitted changes, because then the notebook does not match any commit."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "lookfirst", "reports/REPORT_TEMPLATE.md"],
                                        cwd=ROOT, text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def build(model, mode, ran_by, methods, dtype=None):
    cells = [md(INTRO),
             code(CONFIG.format(model=model, mode=mode, ran_by=ran_by, methods=methods, commit=commit(),
                              dtype=dtype)),
             code(INSTALL), code(LOGIN), code(FOLDERS)]
    for path in sorted(glob.glob(os.path.join(ROOT, "lookfirst", "*.py"))):
        cells.append(code(f"%%writefile lookfirst/{os.path.basename(path)}\n" + open(path, encoding="utf-8").read()))
    template = open(os.path.join(ROOT, "reports", "REPORT_TEMPLATE.md"), encoding="utf-8").read()
    cells.append(code("%%writefile reports/REPORT_TEMPLATE.md\n" + template))
    cells += [code(CASES), code(RUN), code(PREVIEW), code(SCORE), code(ARCHIVE)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["gemma", "medgemma", "qwen", "lingshu"])
    ap.add_argument("--mode", default="full", choices=["smoke", "pilot", "full"])
    ap.add_argument("--ran-by", default="(name)")
    ap.add_argument("--methods", default="B0,B1,B2,B3,B4,B5,A1,LF")
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="override the precision in config.py, e.g. float32 if 16-bit replies are broken")
    ap.add_argument("--tag", default="", help="suffix for the notebook name, e.g. part2")
    ap.add_argument("--user", default="KAGGLE_USERNAME", help="your Kaggle username (needed only for the API push)")
    ap.add_argument("--resume-from", default=None,
                    help="Kaggle notebook whose output to continue, e.g. user/lookfirst-qwen-full-part1")
    args = ap.parse_args()
    slug = f"lookfirst-{args.model}-{args.mode}" + (f"-{args.tag}" if args.tag else "")
    out = os.path.join(ROOT, "kaggle", slug)
    os.makedirs(out, exist_ok=True)
    notebook = build(args.model, args.mode, args.ran_by, args.methods, args.dtype)
    json.dump(notebook, open(os.path.join(out, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [],
        "kernel_sources": [args.resume_from] if args.resume_from else [], "model_sources": [],
    }
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print("written:", out)


if __name__ == "__main__":
    main()
