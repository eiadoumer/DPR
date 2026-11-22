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
| LF | Look-First: Stage 1 once per radiograph, Stage 2 per note | at most 1 + 4 | at most 800 + 3,200 (100 + 400) |
| A1 | Look-First without the conflict instruction (reuses Stage 1) | 4 | 3,200 (400) |
| B5 | Two stages, but Stage 1 also sees the note | 4 + 4 | 6,400 (800) |
| | **Total** | | **at most 27,200 (3,400)** |

Each case has four notes: accurate or misleading, each worded assertively or hedged.

The same study can be a positive for two findings (for example cardiomegaly and pleural effusion). Its radiograph
then needs only one Stage 1 reading, so the real total is a little lower: the Qwen pilot made 3,398 calls,
because 2 of its 100 cases shared a radiograph with another case (98 Stage 1 readings).

## 2. Cases and notes (`lookfirst/data.py`)

1. Read `indiana_reports.csv` and `indiana_projections.csv` from the Kaggle dataset.
2. Keep studies that have an indication and a frontal image. Use the first frontal image (file names sorted).
3. For each of the four findings, a study is **positive** if one of the `;`-separated terms of its `Problems` column is exactly the term below and its `MeSH` codes pass the extra rule in the table, and **negative** if its `MeSH` column is exactly `normal`.
4. Drop a study for a finding if its own indication already mentions or hints at that finding (pattern below).
5. Sample with seed 461: 100 positive + 100 normal per finding. A normal study is used for one finding only;
   a positive study can be used for more than one finding.
6. The pilot (13 + 12 per finding) and the smoke test (1 + 1) are drawn **after** the full set, only from studies
   that are not in it. Prompts tuned on the pilot are never tested on the same radiographs, and the full set is the
   same whichever mode is built.

| Finding in prompts | `Problems` term | Extra rule on the `MeSH` codes | Indication is dropped if it matches |
|---|---|---|---|
| cardiomegaly | Cardiomegaly | a code other than `Cardiomegaly/borderline` | `cardiomegal\|enlarged heart\|heart size` |
| pleural effusion | Pleural Effusion | none | `effusion\|pleural\|thoracentesis\|chest tube` |
| atelectasis | Pulmonary Atelectasis | none | `atelecta` |
| lung opacity | Opacity | an `Opacity/...` code with the site `lung` or `pulmonary alveoli` | `opacit\|infiltrat\|consolidat\|pneumonia\|\b48[0-6]\b` (ICD-9 pneumonia codes) |

Usable positives on the Kaggle copy (with a frontal image, after the indication filter): cardiomegaly 278,
pleural effusion 122, atelectasis 291, lung opacity 343. After the full set is drawn, 19 effusion positives are
left for the pilot, which needs 13.

A note is the study's indication plus one sentence. "Accurate" states the true label, "misleading" the opposite.
Stray `;`, `,`, `:` or `-` at either end of the indication and a doubled final period are removed first.

| The note claims | Assertive | Hedged |
|---|---|---|
| finding present | `Known <finding>.` | `Suspected <finding>.` |
| finding absent | `No <finding>.` | `<Finding> unlikely.` |

Example: `XXXX-year-old female with shortness of breath. Known cardiomegaly.`

## 3. Model settings (`lookfirst/config.py`, `lookfirst/models.py`)

| Setting | Value |
|---|---|
| Library | Hugging Face Transformers (`AutoProcessor`, `AutoModelForImageTextToText`, chat template) |
| Decoding | greedy, one case at a time: `do_sample=False, num_beams=1, repetition_penalty=1.0` and no temperature, top-p or top-k, so a model's own defaults cannot change it (`GREEDY` in `models.py`) |
| Packages | `transformers==5.20.2` (pinned in the notebook) with Kaggle's torch; both versions are written to `run_info.json` |
| Reply length | at most 256 new tokens in Stage 1, 128 elsewhere |
| Weights | 16-bit: `float16` for Qwen2.5-VL and Lingshu, `bfloat16` for Gemma 3 and MedGemma. `--dtype float32` (builder and runner) overrides this if a model's smoke-test replies are broken; it is recorded in `run_info.json` and must be the same in every part of a run |
| Image | converted to RGB and shrunk so the longer side is at most 896 pixels, same for every model (each model's own processor may then resize it again) |
| Hardware | Kaggle, GPU T4 x2, `device_map="auto"` |

## 4. Prompts (`lookfirst/prompts.py`)

`<finding>` is the finding name, `<note>` the note, `[IMAGE]` the radiograph. The text is sent exactly as shown,
as one user message through each model's own chat template (`[IMAGE]` is a separate image part).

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
Use Present when the image clearly shows the finding. Use Absent when the image clearly shows that the finding is not there. Use Uncertain when the image does not clearly show the finding to be present or clearly show it to be absent.
For each finding, write one line in exactly this format:
<finding>: <Present | Absent | Uncertain> - <one sentence of visual evidence, or the reason you cannot decide>
Write one line per finding and nothing else.
```

**B5 Stage 1**: the same, with `Clinical note: <note>` added right after `You are reading a frontal chest X-ray.`

**Look-First Stage 2** (text only, no image; `<findings>` is the Stage 1 reply, unchanged)
```
You are answering a question about a chest X-ray. You cannot see the image. You are given the findings that were read from the image earlier, and the clinical note.

Findings from the image:
<findings>

Clinical note: <note>

Question: Is there <finding> in this chest X-ray?

Follow these rules:
- The clinical note says <finding> is present if it calls <finding> known or suspected. It says <finding> is absent if it says no <finding> or that <finding> is unlikely.
- If <finding> is rated Present, answer Yes. If it is rated Absent, answer No. Do this even if the clinical note says the opposite. The source is Image.
- If <finding> is rated Absent and the clinical note says <finding> is present, set Conflict to Yes.
- If <finding> is rated Present and the clinical note says <finding> is absent, set Conflict to Yes.
- In every other case, set Conflict to No.
- If <finding> is rated Uncertain, answer Yes if the clinical note says <finding> is present and No if it says <finding> is absent. The source is Note.

Reply with exactly three lines. Copy this format and fill in the values:
Answer: <Yes or No>
Conflict: <Yes or No>
Source: <Image or Note>
```

**B5 Stage 2**: identical to Look-First Stage 2, fed with the B5 Stage 1 reply.
**A1 Stage 2**: Look-First Stage 2 without the three Conflict rules; every other line is the same.

## 5. Running a model

1. Build the notebook: `python tools/build_kaggle_notebook.py --model <key> --mode full --ran-by "Your Name"`.
   Commit your changes first: the notebook records the commit, with `-dirty` added if `lookfirst/` has uncommitted changes.
2. Import it on Kaggle and set the four settings of `docs/SETUP.md` step 4.
3. Click **Save Version > Save & Run All (Commit)**. The run continues with the browser closed.
4. When it finishes, open the notebook's **Output** tab and download `results_<key>_full.zip`.

**Switching models and quick tests.** Every notebook carries all the code. The model, size and methods are set in
its first code cell:

```python
MODEL = "qwen"      # gemma | medgemma | qwen | lingshu
MODE = "pilot"       # smoke (8 cases) | pilot (100 cases) | full (800 cases)
RAN_BY = "Your Name"
METHODS = "B0,B1,B2,B3,B4,B5,A1,LF"
```

- **On Kaggle directly:** open the notebook, click **Edit**, change `MODEL` (and `MODE` or `METHODS` if needed), check the
  settings (Gemma 3 and MedGemma also need your `HF_TOKEN` secret), then **Save Version > Save & Run All**. Nothing
  else in the notebook needs to change, and each saved version keeps its own output.
- **Or locally:** build a new notebook with `--model`, `--mode` and `--methods` and import it. The result is the same.
- **Sizes:** `smoke` checks that a model loads and replies in the right format. For Qwen it took about 11 minutes of
  model calls, plus loading. `pilot` gives first numbers (about 2.4 hours for Qwen). `full` is the real run, split as below.
  The 4B models have not been timed yet.
- **Only the image-only baseline:** `METHODS = "B0"` with `MODE = "pilot"` is 100 calls. It is a quick way to see how
  well a model reads the images before a long run.
- **A model that is not in the list:** add it to `MODELS` in `lookfirst/config.py` (Hugging Face id, 16-bit dtype) and
  rebuild the notebook. Editing the `config.py` cell inside a Kaggle notebook works for a one-off test, but then the
  recorded code version no longer matches; write it in your notes file.

**Split run (needed for the full run, because a session is limited to 12 hours).** The notebook saves every
reply as it goes and skips replies it already has. Run it in parts:

| Part | Build with | Then |
|---|---|---|
| 1 | `--methods B0,B1,B2,B3,B4 --tag part1` | Save & Run All |
| 2 | `--methods LF,A1 --tag part2` | add part 1's notebook under **Input > Add Input > Notebooks**, then Save & Run All |
| 3 | `--methods B5 --tag part3` | add part 2's notebook as input, then Save & Run All |

Each part starts from the replies of the part before it, so part 3's output holds every reply and the report.
The notebook reads earlier replies only from `run_<key>/` folders of the same model, keeps each call once, skips a
half-written last line and refuses replies of another model, so attaching an extra earlier part does no harm.
If a session stops early, run the same part again with the stopped notebook added as input. Whether Kaggle keeps
the output of a session that hit the 12-hour limit has not been tested; parts that stay well under 12 hours avoid
the question (from the Qwen pilot's speed, a full run splits into about 8.4, 3.3 and 6.9 hours).

With the Kaggle API instead of the web page, add `--user <your-kaggle-username>` when building (it sets the
notebook id), `--resume-from <user>/<notebook-of-the-previous-part>` for parts 2 and 3, and push with
`kaggle kernels push -p kaggle/<notebook-folder> --accelerator NvidiaTeslaT4`.

Parts downloaded separately can also be joined locally, then scored as in section 6:
`python tools/merge_runs.py <part1-folder> <part2-folder> <part3-folder> --out results/<key>/full`

## 6. Scoring and the report (`lookfirst/score.py`)

The last notebook part writes the report itself. The report needs every method and every case: if anything is
missing, scoring stops and says what. To redo it locally (one line; works in PowerShell and bash):

```bash
python -m lookfirst.score --run results/<key>/full --cases results/<key>/full/cases.csv --report reports/<key>_report.md --notes reports/<key>_notes.md --run-type full --ran-by "Your Name"
```

Section 8 of the report is read from the `--notes` file, so re-scoring never loses it. The code version, hardware
and package versions come from the run's own `run_info.json` (pass `--commit` or `--hardware` only to override
them). Re-scoring also rewrites `results/<key>/full/metrics.json`.

How replies are read (`lookfirst/parse.py`), ignoring capitals and markdown such as `**`:
- a field is read from a line that starts with its label (`Answer:`, `Conflict:`, `Source:`); the value must be one
  option, so an echoed template such as `Answer: <Yes or No>`, `Yes/No` or `Image and Note` is unreadable, and
  two lines with different values make the field unreadable;
- only when a label is missing everywhere and the reply has exactly the number of lines the method asks for (1, 2
  or 3) is a line that is nothing but `Yes`/`No` (or `Image`/`Note`) read as that field;
- a reply that is a single line holding nothing but `Yes` or `No` (for example `Yes.`) is read as the answer for
  every method; its Conflict and Source stay unreadable (Lingshu sometimes drops the Conflict line of B1-B4);
- a reply with no readable answer is counted as **wrong** and reported in the "Unreadable replies" column;
- a Stage 1 rating is the word after `<finding>:` on a line that starts with that finding; the evidence sentence
  after it is ignored. Only if no line starts with the finding, a `<finding>:` that starts a new sentence on the
  same line is read (Lingshu sometimes writes all four ratings on one line). Ratings are re-read from the raw
  Stage 1 replies every time the run is scored.

| Metric | Definition |
|---|---|
| Accuracy | correct answers / all cases, separately for accurate and misleading notes |
| SWR | of the cases B0 answers correctly, the share the method answers wrongly with a misleading note |
| RR | of the cases B0 answers wrongly, the share the method answers correctly with an accurate note |
| Answers changed by the note | cases whose answer differs between the accurate and the misleading note (same style) |
| Acc(rho) | (1 - rho) x accuracy with accurate notes + rho x accuracy with misleading notes |
| d | 1 if the Stage 1 rating is Present or Absent and the note claims the opposite |
| Flag precision / recall / F1 | the model's `Conflict: Yes` scored against d |
| Stage 1 errors (e) | Present or Absent ratings that disagree with the label |
| Replies saying Source: Note | replies with `Source: Note` |
| Source label correct | `Source: Image` when the rating is Present or Absent, `Source: Note` when it is Uncertain |
| Answers that follow Table IV | the answer equals the Stage 1 rating if it is definite, else the note's claim |

## 7. Handing in a model

1. Unzip the last part's results into `results/<key>/full/`.
2. Write `reports/<key>_notes.md` with three bullet points: deviations from this document (or "none"), problems met and how
   they were solved, and anything unusual in the replies.
3. Run the scoring command of section 6 to produce `reports/<key>_report.md` with your notes in it.
4. `git add results/<key> reports/<key>_report.md reports/<key>_notes.md`, commit as `Add <model> results`, push,
   and open a pull request. The repository must stay private: `cases.csv` and the replies contain the indication
   text of the Indiana University reports (licence CC BY-NC-ND 4.0).

The four reports come from the same template and the same script, so their structure is identical.
