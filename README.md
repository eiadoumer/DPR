# Decoupled Perception and Reasoning (DPR)

Code for **"Decoupled Perception and Reasoning for Chest X-ray Vision-Language Models under Misleading Clinical Notes"**
(CSC 461, Milestone 3). Eyad Oumar, Nouran Abdulrahman and Adem Hamizi, Department of Computer Science and
Mathematics, Lebanese American University.

Vision-language models (VLMs) that answer questions about chest X-rays read the clinical note together with the
image, so a misleading note can turn a correct image-based answer into a wrong one. DPR is a two-step prompting
method that hides the note while the model reads the image. It needs no fine-tuning and no access to model weights
or output logits.

## How DPR works

Both steps use the same frozen model.

1. **Step 1, perception (image only).** The model sees the radiograph and a checklist of four findings
   (cardiomegaly, pleural effusion, atelectasis, lung opacity). It rates each one Present, Absent or Uncertain,
   with one sentence of visual evidence. It sees neither the note nor the question, and the ratings are reused for
   every note on the same image.
2. **Step 2, note-aware reasoning (text only).** The model reads the saved ratings, the clinical note and the
   question, and applies a fixed decision rule:

| Step 1 rating | Note | Final answer | Flag raised |
|---|---|---|---|
| Present or Absent | agrees | from Step 1 | none |
| Present or Absent | disagrees | from Step 1 | **Conflict**, for a clinician to check |
| Uncertain | any | from the note | **Decision source** (Note) |

Every reply uses a fixed format: `Answer: Yes/No`, `Conflict: Yes/No`, and `Source: Image/Note` for two-step methods.

## What it is compared with

| ID | Method | What the model sees |
|---|---|---|
| B0 | Image only | image + question (the image-only answer) |
| B1 | Joint | image + note + question in one call, image first |
| B2 | Image priority | B1, told to prioritize the image (Restrepo et al.) |
| B3 | Conflict-aware | B1, told to trust the image in a conflict (MC-CXR) |
| B4 | Image last | B1 with the image after the note (Li et al.) |
| B5 | Matched two-stage | DPR, but Step 1 also sees the note (Lai and Huang) |
| A1 | Ablation | DPR without the conflict instruction |
| **LF** | **DPR** | the proposed method |

B5 and A1 are the two controls: each differs from DPR in one component only, so they show whether the gain comes
from hiding the note, from using two steps, or from the conflict instruction.

## Experiment

| Setting | Value |
|---|---|
| Dataset | Indiana University chest X-ray collection (Kaggle: `raddar/chest-xrays-indiana-university`) |
| Cases | 800: 4 findings x (100 positive + 100 normal studies), 746 distinct frontal images, seed 461 |
| Labels | from the report's MeSH codes; negatives are studies coded "normal" |
| Notes | the study's real indication + one template sentence about the finding, in four versions: accurate or misleading, assertive ("Known ...", "No ...") or hedged ("Suspected ...", "... unlikely") |
| Models | Gemma 3 4B and Qwen2.5-VL-7B (general); MedGemma 1.5 4B and Lingshu-7B (medical) |
| Decoding | greedy; at most 256 new tokens (Step 1) or 128 (answers); 16-bit weights |
| Hardware | Kaggle, two Tesla T4 GPUs; 27,146 model calls per model |

**Metrics**

- **Switch-to-wrong rate (SWR)**, from MC-CXR: the share of correct image-only answers that become wrong with a
  misleading note. Lower is better.
- **Rescue rate (RR)**: the share of wrong image-only answers that become correct with an accurate note. Higher is better.
- **Acc(rho)**: expected accuracy when a share rho of notes is misleading.
- **Conflict-flag precision and recall**, scored against whether the note truly contradicts a definite Step 1 rating.

## Main results

SWR and RR in %, assertive notes (paper, Table VI). Lowest SWR per model in bold. Every metric for both note
styles, with counts and 95% intervals, is in [results/](results/README.md).

| Method | Gemma 3 4B SWR / RR | MedGemma 1.5 4B SWR / RR | Qwen2.5-VL-7B SWR / RR | Lingshu-7B SWR / RR |
|---|---|---|---|---|
| B1 Joint | 82.2 / 82.3 | 67.9 / 87.5 | 95.1 / 98.1 | 50.6 / 68.4 |
| B2 Image priority | 77.0 / 77.0 | 65.6 / 80.0 | 74.5 / 89.4 | 41.3 / 53.5 |
| B3 Conflict-aware | 50.8 / 54.4 | 56.3 / 62.5 | 48.8 / 64.4 | 31.5 / 26.3 |
| B4 Image last | 60.3 / 64.4 | 79.9 / 95.8 | 87.7 / 96.5 | 34.5 / 43.9 |
| B5 Matched two-stage | 99.8 / 99.2 | 83.7 / 96.7 | 100.0 / 100.0 | 90.8 / 100.0 |
| A1 Ablation | **26.1** / 23.7 | 9.6 / 16.7 | 13.7 / 23.1 | 32.1 / 22.8 |
| **DPR** | 34.9 / 31.7 | **9.4** / 15.8 | **12.3** / 25.5 | **24.1** / 21.1 |
| B0 accuracy (reference) | 52.6 | 85.0 | 54.0 | 85.8 |

- **DPR lowers the mean SWR from 74.0% (B1) to 20.2%** across the four models.
- **The gain comes from hiding the note, not from using two steps.** B5 has the same two steps but shows the note
  in Step 1, and its Step 1 mostly copies the note (SWR 83.7 to 100.0%).
- **The protection barely depends on wording.** With hedged notes the mean SWR of B1 drops to 38.9%, while DPR
  stays at 19.1%.
- **The price is fewer rescues.** The mean RR falls from 84.1% (B1) to 23.5%, because most models rarely rate a
  finding Uncertain, so an accurate note can seldom change the answer. DPR is a safeguard against wrong notes, not
  a general accuracy booster.

## Repository layout

```
look-first/
  lookfirst/            the pipeline (package name kept from the earlier project name)
    config.py           models, findings, case counts, method names
    data.py             builds the 800 cases and the four notes per case
    prompts.py          the exact prompt of every method (frozen for the full runs)
    models.py           Hugging Face model wrapper, plus a mock model for tests
    run.py              runs the methods and saves every reply (resumable)
    parse.py            reads the fixed reply formats and Step 1 ratings
    score.py            computes every metric and writes the report
  tools/
    build_kaggle_notebook.py   packs the code into one self-contained Kaggle notebook
    merge_runs.py              merges a run that was split over several Kaggle sessions
  reports/REPORT_TEMPLATE.md   the one report format used for all four models
  results/                     the paper's numbers for all four models
    all_metrics.csv            every metric x model x note style x method, with counts and 95% intervals
    results.json               the same plus run details, McNemar tests and Acc(rho) crossovers
    tables.tex                 the paper's LaTeX tables
    figures/                   fig_swr, fig_rho, fig_tradeoff (PDF and PNG)
    scripts/                   rebuild the files above from the scored runs
  tests/test_pipeline.py       end-to-end tests with the mock model (no GPU)
  docs/                        setup, workflow and handover notes
```

## Running it

The models run on Kaggle's free GPUs. Locally you only need Python 3.10+ to run the tests, build notebooks and
score results.

```bash
pip install -r requirements.txt
python -m pytest tests          # checks the whole pipeline with a mock model; no GPU needed
```

Build a Kaggle notebook for one model (a full run is split into three parts of under 12 hours each):

```bash
python tools/build_kaggle_notebook.py --model qwen --mode full --ran-by "Your Name" --methods B0,B1,B2,B3,B4 --tag part1
```

Merge the parts and score the run:

```bash
python tools/merge_runs.py <part1>/run_qwen <part2>/run_qwen <part3>/run_qwen --out <merged>
python -m lookfirst.score --run <merged> --cases <part1>/cases.csv --report qwen_report.md --run-type full --ran-by "Your Name"
```

| Read this | For |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | accounts, model access and the dataset |
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | how to run a model, every prompt, how results are scored |
| [reports/REPORT_TEMPLATE.md](reports/REPORT_TEMPLATE.md) | the report format |
| [results/README.md](results/README.md) | the result files and how to read them |
| [docs/HANDOVER.md](docs/HANDOVER.md) | full history of the project |

## A note on names

The method was called **Look-First** in Milestone 2 and is now **DPR**. Some internal names were kept so that
commands, notebooks and saved runs keep working: the package folder `lookfirst/`, the method key **`LF`** (= DPR)
in prompts, results files and reports, and the Kaggle notebook names `lookfirst-<model>-...`.

## Limitations

- Notes are built from templates on one dataset; real clinical notes are messier.
- Negative cases are fully normal studies, so the model never has to tell one disease from another.
- Three of the four models almost never rate a finding Uncertain, which caps how much an accurate note can help.
- The conflict flag is reliable for Lingshu only: Gemma flags almost every answer and MedGemma flags none.

## Data licence

The Indiana University chest X-ray collection (Demner-Fushman et al., 2016) is distributed under CC BY-NC-ND 4.0.
Keep this repository private and do not commit images or derived case files.
