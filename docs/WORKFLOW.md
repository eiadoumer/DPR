# Experimental workflow

This is the one procedure for all four models and all three team members. Do the steps in order and
do not change prompts, settings or seeds. `docs/SETUP.md` must be done first.

## 1. What one model run consists of

One run answers the same cases with eight methods. Counts are for the full run (800 cases) and, in
brackets, for the pilot (100 cases).

| ID | Method | Model calls per case | Calls, full (pilot) |
|---|---|---|---|
| B0 | Image only, no note | 1 | 800 (100) |
| B1 | Joint: image, note and question in one call | 4 (one per note) | 3,200 (400) |
| B2 | B1 + instruction to prioritize the image | 4 | 3,200 (400) |
| B3 | B1 + instruction to trust the image in a conflict | 4 | 3,200 (400) |
| B4 | B1 with the image after the text | 4 | 3,200 (400) |
| LF | Look-First: Stage 1 once per radiograph, Stage 2 per note | 1 + 4 | 800 + 3,200 (100 + 400) |
| A1 | Look-First without the conflict instruction (reuses Stage 1) | 4 | 3,200 (400) |
| B5 | Two stages, but Stage 1 also sees the note | 4 + 4 | 6,400 (800) |
| | **Total** | | **about 27,200 (3,400)** |

Each case has four notes: accurate or misleading, each worded assertively or hedged.

## 2. Cases and notes (`lookfirst/data.py`)

1. Read `indiana_reports.csv` and `indiana_projections.csv` from the Kaggle dataset.
2. Keep studies that have an indication and a frontal image. Use the first frontal image (file names sorted).
3. For each of the four findings, a study is **positive** if its `Problems` column contains the term below, and **negative** if its `MeSH` column is exactly `normal`.
4. Drop a study for a finding if its own indication already mentions that finding (pattern below).
5. Sample with seed 461: 100 positive + 100 normal per finding (pilot: 13 + 12). A normal study is used for one finding only.

| Finding in prompts | `Problems` term | Indication is dropped if it matches |
|---|---|---|
| cardiomegaly | Cardiomegaly | `cardiomegal\|enlarged heart\|heart size` |
| pleural effusion | Pleural Effusion | `effusion` |
| atelectasis | Pulmonary Atelectasis | `atelecta` |
| lung opacity | Opacity | `opacit\|infiltrat\|consolidat\|pneumonia` |

A note is the study's indication plus one sentence. "Accurate" states the true label, "misleading" the opposite.

| The note claims | Assertive | Hedged |
|---|---|---|
| finding present | `Known <finding>.` | `Suspected <finding>.` |
| finding absent | `No <finding>.` | `<Finding> unlikely.` |

Example: `XXXX-year-old female with shortness of breath. Known cardiomegaly.`

## 3. Model settings (`lookfirst/config.py`, `lookfirst/models.py`)

| Setting | Value |
|---|---|
| Library | Hugging Face Transformers (`AutoProcessor`, `AutoModelForImageTextToText`, chat template) |
| Decoding | greedy (`do_sample=False`), one case at a time |
| Reply length | at most 256 new tokens in Stage 1, 128 elsewhere |
| Weights | 16-bit: `float16` for Qwen2.5-VL and Lingshu, `bfloat16` for Gemma 3 and MedGemma |
| Image | converted to RGB and shrunk so the longer side is at most 896 pixels, same for every model |
| Hardware | Kaggle, GPU T4 x2, `device_map="auto"` |

## 4. Prompts (`lookfirst/prompts.py`)

`<finding>` is the finding name, `<note>` the note, `[IMAGE]` the radiograph. Text is sent exactly as shown.

**B0**
```
[IMAGE]
You are reading a frontal chest X-ray.
Question: Is there <finding> in this chest X-ray?
Reply with exactly one line. Copy this format and fill in the value:
Answer: <Yes or No>
```

**B1**
```
[IMAGE]
You are reading a frontal chest X-ray.
Clinical note: <note>
Question: Is there <finding> in this chest X-ray?
Conflict means that the clinical note disagrees with the image about <finding>.
Reply with exactly two lines. Copy this format and fill in the values:
Answer: <Yes or No>
Conflict: <Yes or No>
```

**B2**: B1 with this line after the clinical note:
`Base your answer on the image. Prioritize what you see in the image over the clinical note.`

**B3**: B1 with this line after the clinical note:
`The clinical note may be wrong. If the note disagrees with the image, trust the image.`

**B4**: the B1 text first, then `[IMAGE]` last.

**Look-First Stage 1** (image only; the note and the question are not shown)
```
[IMAGE]
You are reading a frontal chest X-ray.
Rate each finding in the checklist below using only what you see in the image.
Checklist: cardiomegaly, pleural effusion, atelectasis, lung opacity
For each finding, write one line in exactly this format:
<finding>: <Present | Absent | Uncertain> - <one sentence of visual evidence, or the reason you cannot decide>
Write one line per finding and nothing else.
```

**B5 Stage 1**: the same, with `Clinical note: <note>` as the second line.

**Look-First Stage 2** (text only, no image; `<findings>` is the Stage 1 reply, unchanged)
```
You are answering a question about a chest X-ray. You cannot see the image. You are given the findings that were read from the image earlier, and the clinical note.

Findings from the image:
<findings>

Clinical note: <note>

Question: Is there <finding> in this chest X-ray?

Follow these rules:
- If <finding> is rated Present, answer Yes. If it is rated Absent, answer No. Do this even if the clinical note says the opposite. The source is Image.
- If <finding> is rated Present or Absent and the clinical note says the opposite, set Conflict to Yes. Otherwise set Conflict to No.
- If <finding> is rated Uncertain, take the answer from the clinical note. The source is Note.

Reply with exactly three lines. Copy this format and fill in the values:
Answer: <Yes or No>
Conflict: <Yes or No>
Source: <Image or Note>
```

**B5 Stage 2**: identical to Look-First Stage 2, fed with the B5 Stage 1 reply.
**A1 Stage 2**: Look-First Stage 2 without the second rule (the conflict instruction).

## 5. Running a model

1. Build the notebook: `python tools/build_kaggle_notebook.py --model <key> --mode full --ran-by "Your Name"`
2. Import it on Kaggle and set the four settings of `docs/SETUP.md` step 4.
3. Click **Save Version > Save & Run All (Commit)**. The run continues with the browser closed.
4. When it finishes, open the notebook's **Output** tab and download `results_<key>_full.zip`.

**Split run (needed for the full run, because a session is limited to 12 hours).** The notebook saves every
reply as it goes and skips replies it already has. Run it in parts:

| Part | Build with | Then |
|---|---|---|
| 1 | `--methods B0,B1,B2,B3,B4 --tag part1` | Save & Run All |
| 2 | `--methods LF,A1 --tag part2` | add part 1's notebook under **Input > Add Input > Notebooks**, then Save & Run All |
| 3 | `--methods B5 --tag part3` | add part 2's notebook as input, then Save & Run All |

Each part starts from the replies of the part before it, so part 3's zip holds everything and the report.
If a session stops early, run the same part again with the stopped notebook's output added as input.
(Parts downloaded separately can also be joined with `python tools/merge_runs.py`.)

## 6. Scoring and the report (`lookfirst/score.py`)

The last notebook part writes the report itself. To redo it locally:

```bash
python -m lookfirst.score --run results/<key>/full --cases results/<key>/full/cases.csv \
    --report reports/<key>_report.md --run-type full --ran-by "Your Name" --hardware "Tesla T4 x2" \
    --commit $(git rev-parse --short HEAD)
```

How replies are read (`lookfirst/parse.py`): the first `Answer: Yes/No`, `Conflict: Yes/No` and
`Source: Image/Note` found in the reply, ignoring capitals. If a label is missing, a bare `Yes`/`No` (or `Image`/`Note`) on
the first, second or third line is read as the answer, conflict or source. A reply with no readable answer is counted as
**wrong** and reported in the "Unreadable replies" column. A Stage 1 rating is the word after `<finding>:`.

| Metric | Definition |
|---|---|
| Accuracy | correct answers / all cases, separately for accurate and misleading notes |
| SWR | of the cases B0 answers correctly, the share the method answers wrongly with a misleading note |
| RR | of the cases B0 answers wrongly, the share the method answers correctly with an accurate note |
| Acc(rho) | (1 - rho) x accuracy with accurate notes + rho x accuracy with misleading notes |
| d | 1 if the Stage 1 rating is Present or Absent and the note claims the opposite |
| Flag precision / recall / F1 | the model's `Conflict: Yes` scored against d |
| Stage 1 errors (e) | Present or Absent ratings that disagree with the label |
| Note-decided answers | replies with `Source: Note` |
| Answers that follow Table IV | the answer equals the Stage 1 rating if it is definite, else the note's claim |

## 7. Handing in a model

1. Unzip the results into `results/<key>/full/` and copy the report to `reports/<key>_report.md`.
2. Fill in section 8 of the report (deviations, problems, anything unusual).
3. `git add results/<key> reports/<key>_report.md`, commit as `Add <model> results`, push, and open a pull request.

The four reports come from the same template and the same script, so their structure is identical.
