# Setup guide (one page)

Every team member does the same steps. Nothing is installed on your laptop except Git and Python,
and the models never run locally: they run on Kaggle's free GPUs.

## 1. Accounts (10 minutes, once)

| What | Where | Why |
|---|---|---|
| GitHub access | ask Eiad to add you to `eiadoumer/look-first` (private) | the code, prompts and reports |
| Kaggle account, **phone verified** | kaggle.com > Settings > Phone Verification | GPU and internet are locked until verified |
| Hugging Face account | huggingface.co/join | only if you run Gemma 3 or MedGemma |

## 2. Model access

| Model (key) | Hugging Face ID | What you must do |
|---|---|---|
| Gemma 3 4B (`gemma`) | `google/gemma-3-4b-it` | open the page while logged in and accept the licence |
| MedGemma 1.5 4B (`medgemma`) | `google/medgemma-1.5-4b-it` | open the page and accept the Health AI Developer Foundations terms |
| Qwen2.5-VL-7B (`qwen`) | `Qwen/Qwen2.5-VL-7B-Instruct` | nothing |
| Lingshu-7B (`lingshu`) | `lingshu-medical-mllm/Lingshu-7B` | nothing |

For the two Google models, create a token at huggingface.co > Settings > Access Tokens (type **Read**).
You will paste it into Kaggle in step 4. Never put a token in the code or in GitHub.

## 3. Get the code

```bash
git clone https://github.com/eiadoumer/look-first.git
cd look-first
pip install -r requirements.txt
python -m pytest tests
```

The last command must print `4 passed`. It checks the whole pipeline with a fake model, so it needs no GPU.

## 4. Kaggle notebook settings

Build the notebook for your model (replace the model key and your name):

```bash
python tools/build_kaggle_notebook.py --model lingshu --mode full --ran-by "Your Name"
```

On kaggle.com choose **Create > New Notebook > File > Import Notebook** and upload
`kaggle/lookfirst-<model>-full/lookfirst-<model>-full.ipynb`. Then set, in the right-hand panel:

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x2** |
| Internet | **On** |
| Input > Add Input > Datasets | `raddar/chest-xrays-indiana-university` |
| Add-ons > Secrets (Google models only) | name `HF_TOKEN`, value = your Hugging Face token, attached to this notebook |

## 5. Dataset

Nothing to download. The Indiana University chest X-ray collection (3,851 reports, 7,466 images) is the
Kaggle dataset you attached in step 4. The notebook reads `indiana_reports.csv`, `indiana_projections.csv`
and the PNG images directly. Licence: CC BY-NC-ND 4.0, so do not re-upload the images or reports anywhere.

## 6. Limits to plan around

- Kaggle gives **30 GPU-hours per week** and **12 hours per session**. One full model run is larger than one session, so follow the "split run" steps in `docs/WORKFLOW.md`.
- Run one model per person at a time. Do not change any prompt or setting; if something fails, write it in section 8 of the report and tell the team.

Next: `docs/WORKFLOW.md`.
