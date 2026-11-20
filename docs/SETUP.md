# Setup guide (one page)

Every team member does the same steps, **with their own accounts**. Nobody uses another member's accounts, tokens,
notebooks or repositories. The models never run on your laptop: they run on Kaggle's free GPUs. Locally you only
need Git and Python 3.10 or newer, to run the tests, build notebooks and score results.

## 1. Accounts (10 minutes, once)

| What | Where | Why |
|---|---|---|
| Project files | the folder you were given; keep your work in your own or your team's **private** Git repository | the code, prompts and reports |
| Your own Kaggle account, **phone verified** | kaggle.com > Settings > Phone Verification | GPU and internet are locked until verified |
| Your own Hugging Face account | huggingface.co/join | only if you run Gemma 3 or MedGemma |
| Kaggle API token (optional) | kaggle.com > Settings > API, or `kaggle auth login` | only to push notebooks from the command line; see `docs/HANDOVER.md` section 2.1 |

## 2. Model access

| Model (key) | Hugging Face ID | What you must do |
|---|---|---|
| Gemma 3 4B (`gemma`) | `google/gemma-3-4b-it` | open the page while logged in and accept the licence |
| MedGemma 1.5 4B (`medgemma`) | `google/medgemma-1.5-4b-it` | open the page and accept the Health AI Developer Foundations terms |
| Qwen2.5-VL-7B (`qwen`) | `Qwen/Qwen2.5-VL-7B-Instruct` | nothing |
| Lingshu-7B (`lingshu`) | `lingshu-medical-mllm/Lingshu-7B` | nothing |

For the two Google models, create your own token at huggingface.co > Settings > Access Tokens (type **Read**).
You will add it to your Kaggle notebook as a secret in step 4. Never put a token in the code or in Git.

## 3. Set up the code

From the project folder you were given:

```bash
cd look-first
pip install -r requirements.txt
python -m pytest tests
```

The last command must print `10 passed`. It checks the whole pipeline with a fake model, so it needs no GPU.
Locally only `pandas` and `pytest` are needed for this; `kaggle` is only for pushing notebooks with the API.

## 4. Kaggle notebook settings

Build the notebook for your model (replace the model key and your name). A full run is split into three
parts (`docs/WORKFLOW.md`, section 5), and each part is its own notebook:

```bash
python tools/build_kaggle_notebook.py --model lingshu --mode full --ran-by "Your Name" --methods B0,B1,B2,B3,B4 --tag part1
```

On kaggle.com choose **Create > New Notebook > File > Import Notebook** and upload
`kaggle/lookfirst-<model>-full-part1/lookfirst-<model>-full-part1.ipynb`. Then set, in the right-hand panel:

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x2** |
| Internet | **On** |
| Input > Add Input > Datasets | `raddar/chest-xrays-indiana-university` |
| Add-ons > Secrets (Google models only) | name `HF_TOKEN`, value = your Hugging Face token, attached to this notebook |

## 5. Dataset

Nothing to download. The Indiana University chest X-ray collection (3,851 reports, 7,466 images, checked on
2026-11-15) is the Kaggle dataset you attached in step 4. The notebook reads `indiana_reports.csv`,
`indiana_projections.csv` and the PNG images directly. Licence: CC BY-NC-ND 4.0. Never publish the images or
reports. Results committed to the repo contain the indication text of the reports, so the repo must stay private.

## 6. Limits to plan around

- Kaggle gives **30 GPU-hours per week** and **12 hours per session**. From the Qwen pilot, one full model run needs about 19 GPU-hours, so it takes three sessions and most of one person's weekly quota.
- Run one model per person at a time. Do not change any prompt or setting; if something fails, write it in your notes file (section 8 of the report) and tell the team.

Next: `docs/WORKFLOW.md`, then `docs/HANDOVER.md` for the current state of the project.
