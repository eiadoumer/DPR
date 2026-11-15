"""Pack the lookfirst package and the report template into one Kaggle notebook.

    python tools/build_kaggle_notebook.py --model qwen --mode pilot --ran-by "Eiad Oumer" --user <kaggle-username>

Writes kaggle/lookfirst-<model>-<mode>/ with the notebook and kernel-metadata.json.
The notebook is self-contained: it can also be uploaded by hand on kaggle.com.
"""
import argparse
import glob
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "raddar/chest-xrays-indiana-university"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build(model, mode, ran_by):
    cells = [md(
        "# Look-First run\n"
        "Settings on the right: **Accelerator = GPU T4 x2**, **Internet = On**, and the dataset "
        f"`{DATASET}` added as input. For Gemma 3 or MedGemma also add a secret named `HF_TOKEN` "
        "(Add-ons > Secrets). Then use **Save Version > Save & Run All**.")]
    cells.append(code(
        f'MODEL = "{model}"      # gemma | medgemma | qwen | lingshu\n'
        f'MODE = "{mode}"       # pilot (100 cases) | full (800 cases)\n'
        f'RAN_BY = "{ran_by}"\n'
        f'COMMIT = "{commit()}"\n'))
    cells.append(code('!pip install -q "transformers>=4.51" accelerate\n'
                      "import transformers, torch\n"
                      'print("transformers", transformers.__version__, "| torch", torch.__version__)\n'
                      'print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])\n'
                      'HARDWARE = " + ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) or "CPU"\n'))
    cells.append(code(
        "# Hugging Face login, needed only for the two Google models\n"
        "try:\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    from huggingface_hub import login\n"
        '    login(UserSecretsClient().get_secret("HF_TOKEN"))\n'
        '    print("logged in to Hugging Face")\n'
        "except Exception as err:\n"
        '    print("no HF_TOKEN secret (fine for qwen and lingshu):", type(err).__name__)\n'))
    cells.append(code("import os\nos.makedirs('lookfirst', exist_ok=True)\nos.makedirs('reports', exist_ok=True)\n"))
    for path in sorted(glob.glob(os.path.join(ROOT, "lookfirst", "*.py"))):
        name = os.path.basename(path)
        cells.append(code(f"%%writefile lookfirst/{name}\n" + open(path, encoding="utf-8").read()))
    template = open(os.path.join(ROOT, "reports", "REPORT_TEMPLATE.md"), encoding="utf-8").read()
    cells.append(code("%%writefile reports/REPORT_TEMPLATE.md\n" + template))
    cells.append(code(
        "import glob\n"
        "reports_csv = glob.glob('/kaggle/input/**/indiana_reports.csv', recursive=True)[0]\n"
        "proj_csv = glob.glob('/kaggle/input/**/indiana_projections.csv', recursive=True)[0]\n"
        "print(reports_csv)\n"
        "!python -m lookfirst.data --reports \"{reports_csv}\" --projections \"{proj_csv}\" --mode {MODE} --out cases.csv\n"
        "import pandas as pd\n"
        "first = pd.read_csv('cases.csv').image_file[0]\n"
        "image_dir = os.path.dirname(glob.glob(f'/kaggle/input/**/{first}', recursive=True)[0])\n"
        "print('images:', image_dir)\n"))
    cells.append(code("!python -m lookfirst.run --model {MODEL} --cases cases.csv --images \"{image_dir}\" --out run_{MODEL}\n"))
    cells.append(code(
        "!python -m lookfirst.score --run run_{MODEL} --cases cases.csv --report {MODEL}_report.md "
        "--run-type {MODE} --ran-by \"{RAN_BY}\" --hardware \"{HARDWARE}\" --commit {COMMIT}\n"
        "from IPython.display import Markdown, display\n"
        "display(Markdown(open(f'{MODEL}_report.md').read()))\n"))
    cells.append(code(
        "import shutil\n"
        "shutil.copy('cases.csv', f'run_{MODEL}/cases.csv')\n"
        "shutil.copy(f'{MODEL}_report.md', f'run_{MODEL}/{MODEL}_report.md')\n"
        "shutil.make_archive(f'results_{MODEL}_{MODE}', 'zip', f'run_{MODEL}')\n"
        "print('download results_%s_%s.zip from the Output tab' % (MODEL, MODE))\n"))
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["gemma", "medgemma", "qwen", "lingshu"])
    ap.add_argument("--mode", default="full", choices=["smoke", "pilot", "full"])
    ap.add_argument("--ran-by", default="(name)")
    ap.add_argument("--user", default="KAGGLE_USERNAME", help="your Kaggle username (needed only for the API push)")
    args = ap.parse_args()
    slug = f"lookfirst-{args.model}-{args.mode}"
    out = os.path.join(ROOT, "kaggle", slug)
    os.makedirs(out, exist_ok=True)
    json.dump(build(args.model, args.mode, args.ran_by), open(os.path.join(out, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print("written:", out)


if __name__ == "__main__":
    main()
