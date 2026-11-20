# Handover: Look-First experiment (CSC 461, Milestone 3)

Written 2026-11-19, updated 2026-11-20. Read this first. It records everything done so far, from setup through the pilot run and the code review, in enough detail for another person or agent to continue without asking.

**Everyone works with their own accounts.** Each member uses their own Kaggle account, their own Kaggle API token, their own Hugging Face account and token, and their own copy of the project files. Nothing in this project needs, or should use, another member's accounts, keys, notebooks or repositories.

## 0. Status at a glance

| Item | State |
|---|---|
| Code (cases, prompts, runner, scorer, report, Kaggle notebook) | done, reviewed, 10 tests pass |
| Docs: `docs/SETUP.md`, `docs/WORKFLOW.md`, `reports/REPORT_TEMPLATE.md` | done, checked against the code |
| Validation run: Qwen2.5-VL-7B, 100-case pilot, all 8 methods | done; its result files were removed on 2026-11-20 to start the experiments fresh, and its numbers are kept in section 7 |
| Full runs (800 cases) of Gemma 3, MedGemma 1.5, Qwen2.5-VL, Lingshu | **not started** |
| Prompt and design decisions raised by the pilot (section 8) | items 1, 2, 4, 5 and 6 **applied on 2026-11-20** (section 8.1); the new prompts have not yet run on a GPU |
| Final paper (Milestone 3) | not started; the time plan in the Milestone 2 paper ends on Nov. 29, 2026 |

The pipeline works end to end. The pilot showed three things that matter more than any bug:
- The baselines follow the note almost completely.
- Qwen reads these findings from the image at about chance level.
- Look-First's Stage 1 never says "Uncertain", so the note never decides an answer.

Read section 7 before running anything else.

## 1. The project in one paragraph

The paper is the submitted Milestone 2 report (`ML_Milstone_2.pdf`, handed over with these files). Its LaTeX source is kept separately, not in this repository.

Vision-language models answering yes/no questions about chest X-rays tend to follow a misleading clinical note. Look-First is a training-free, two-call protocol:
- **Stage 1** sees only the image and a fixed checklist, and rates each finding Present, Absent or Uncertain.
- **Stage 2** reads those ratings, the note and the question as text. It keeps definite ratings, takes the answer from the note only when the rating is Uncertain, and raises a conflict flag when the note contradicts a definite rating.

It is compared with six baselines (B0-B5) and one ablation (A1) on four models: two general models and their medical versions. All runs use the Indiana University chest X-ray collection. The metrics are:
- **SWR (switch-to-wrong rate):** the harm of misleading notes.
- **RR (rescue rate):** the benefit of accurate notes.
- **Acc(rho):** expected accuracy when a share rho of notes is misleading.
- **Conflict-flag precision, recall and F1.**

## 2. What you need and where to get it

| What | Where to get it |
|---|---|
| Project files | the folder you were given (this repository). To keep your work under version control, put it in your own or your team's **private** Git repository; it must stay private (section 13) |
| Submitted Milestone 2 paper | `ML_Milstone_2.pdf`, handed over with these files |
| Kaggle account | your own, with a verified phone number (kaggle.com > Settings > Phone Verification); GPU and internet stay locked until then |
| Dataset | the public Kaggle dataset `raddar/chest-xrays-indiana-university`; you attach it to your notebook, nothing to download |
| Hugging Face account and token | your own, needed only for Gemma 3 and MedGemma (section 2.2) |
| Kaggle API token | your own, optional: only if you want to push and watch notebooks from the command line (section 2.1) |

### 2.1 Kaggle from the command line (optional)

Everything can be done on the Kaggle web page. If you prefer the command line:

1. Install the tool: `pip install kaggle` (version 2 or newer).
2. Sign in with one of these, as the tool itself explains when you run any command without credentials:
   - `kaggle auth login`, which signs in through the browser and stores nothing you have to handle;
   - or create a token at kaggle.com > Settings > API > Generate New Token, then either set it in the environment
     variable `KAGGLE_API_TOKEN` or save it in the file `~/.kaggle/access_token`;
   - older accounts may get a `kaggle.json` file (username and key) instead; it goes in `~/.kaggle/kaggle.json`.
3. Check that it works and see your remaining GPU hours: `kaggle quota`.

Keep the token outside the project folder, never print it, never commit it and never paste it into a chat or a log.
`.gitignore` already excludes `kaggle.json`, `access_token`, `*token*.txt` and `.env`.

### 2.2 Hugging Face token (Gemma 3 and MedGemma only)

1. Create a free account at huggingface.co.
2. While signed in, open `google/gemma-3-4b-it` and `google/medgemma-1.5-4b-it` and accept their licences
   (MedGemma uses the Health AI Developer Foundations terms). Qwen2.5-VL and Lingshu need nothing.
3. Create a token: Settings > Access Tokens > New token, type **Read**.
4. In your Kaggle notebook: Add-ons > Secrets > add a secret named exactly `HF_TOKEN` with the token as its value,
   and switch it on for that notebook. The notebook logs in with it; it never appears in the code.

## 3. What your computer needs

- Git and Python 3.10 or newer. No GPU: the models run only on Kaggle. A laptop GPU is far too small; the 7B models
  need about 16 GB of GPU memory in 16-bit, which is why the notebook uses Kaggle's two T4 GPUs (32 GB).
- Locally you run only the tests, case building, notebook building and scoring: `pip install -r requirements.txt`
  (`pandas`, `pytest`, and `kaggle` if you use the command line).

## 4. Repository layout

```
look-first/
  README.md                     links to the four docs
  requirements.txt              local needs: pandas, pytest, kaggle
  .gitignore                    secrets, images, zips, local case files
  lookfirst/
    config.py                   models, findings, sample sizes, token limits, method names
    data.py                     builds cases.csv (cases + 4 notes each) from the IU tables
    prompts.py                  the exact prompt text of every method (revised after the pilot, then frozen)
    models.py                   HFModel (Transformers, greedy) and MockModel (for tests)
    run.py                      runs the methods, appends every reply to generations.jsonl, resumable
    parse.py                    reads "Answer/Conflict/Source" and Stage 1 ratings from replies
    score.py                    metrics.json + the Markdown report from the template
  tools/
    build_kaggle_notebook.py    packs lookfirst/ + template into one self-contained Kaggle notebook
    merge_runs.py               joins result folders of a split run (same model only)
  tests/test_pipeline.py        10 tests: notes, labels and pilot separation, parsing, prompts, a full mock run, split/resume, merge
  docs/
    SETUP.md                    one-page setup for every member
    WORKFLOW.md                 the procedure, all prompts, scoring rules
    HANDOVER.md                 this file
  reports/
    REPORT_TEMPLATE.md          the one report format used for every model
    <model>_report.md           written by score.py for each run
    <model>_notes.md            section 8 of that report (hand-written, read by score.py --notes)
  results/<model>/<mode>/       created by each run: cases.csv, generations.jsonl, metrics.json, run_info.json
                                (empty for now: the experiments start fresh)
  kaggle/                       built notebooks land here; not kept in the repository (they carry the builder's
                                Kaggle username), rebuild them with tools/build_kaggle_notebook.py
```

## 5. Decisions taken, and why

| Decision | Reason |
|---|---|
| Run on **Kaggle, GPU T4 x2**, with Hugging Face Transformers | The submitted paper says so. The laptop has 2 GB of GPU memory. Two T4s (32 GB) hold the 7B models in 16-bit with `device_map="auto"`. |
| **Not Ollama** | Considered and rejected. MedGemma 1.5 and Lingshu are not in Ollama's official library. Ollama's default downloads are 4-bit, which would contradict the paper's "16-bit weights" and confound the general-vs-medical comparison. |
| **Not Colab** for full runs | The free tier has one T4 (about 15 GB), so the 7B models would have to be compressed. Colab is fine for prompt tests on the 4B models. |
| Dataset from the **Kaggle copy** `raddar/chest-xrays-indiana-university` | It can be attached to a notebook directly, and it has `indiana_reports.csv` (3,851 studies) and `indiana_projections.csv` (7,466 images: 3,818 frontal, 3,648 lateral). The Hugging Face mirror `ykumards/open-i` was used only to explore the tables (its 3,851 reports match). |
| Positive = exact `;`-separated term in `Problems`; negative = `MeSH` exactly `normal` | The labels are coded by hand, as the paper states. 1,379 studies are `normal`. Since 2026-11-20 also: lung opacity needs a lung site in its MeSH code, and borderline-only cardiomegaly is not a positive (section 8.1). |
| Drop a study for a finding if its own indication already mentions or hints at the finding | Enforces the paper's assumption (iii): each note makes one statement about the finding. The hint words were added on 2026-11-20 (section 8.1). |
| Note templates: Known / Suspected / No / ... unlikely | The paper gives "known" and "suspected" for present. The absent wordings were chosen here. |
| 100 positive + 100 normal per finding (full, 800 cases); 13 + 12 per finding (pilot, 100 cases); 1 + 1 (smoke, 8 cases); seed 461. Pilot and smoke come only from studies outside the full set (since 2026-11-20) | Full size is in the paper's Table III. A pilot used to tune prompts must not share radiographs with the test set. |
| B0 replies with `Answer` only, not `Answer` + `Conflict` | B0 sees no note, so a conflict field has no meaning. Approved by the team. |
| Stage 1 error e counts only wrong Present/Absent ratings, and Uncertain is reported separately | An Uncertain rating is not a misreading. Approved by the team. |
| Every reply format is written as a template to copy ("Answer: <Yes or No>") | The first smoke test showed models dropping the labels (section 6, step 7). |
| Greedy decoding with explicit settings (`GREEDY` in `models.py`) and `transformers==5.20.2` pinned | Same decoding and library for every model and member. Added after the pilot (section 9). |
| Section 8 of each report lives in `reports/<model>_notes.md` | Re-scoring rewrites the report; the notes file keeps the hand-written part. |
| Repo **private** | `cases.csv` and the replies contain report text from a CC BY-NC-ND 4.0 dataset. |

## 6. What was done, step by step

1. **Read the submitted Milestone 2 paper** and listed what Milestone 3 needs: four models, the dataset, eight methods, metrics, and a time plan ending Nov. 29.
2. **Explored the dataset** through the Hugging Face mirror (text columns only). Counts on the reports table, before requiring a frontal image:
   - 3,765 studies have an indication.
   - 1,326 of the normal studies have an indication.

   Positives per finding:

   | Finding (`Problems` term) | Positive studies | With an indication | After dropping indications that mention the finding |
   |---|---|---|---|
   | Cardiomegaly | 345 | 343 | 343 |
   | Pleural Effusion | 149 | 145 | 138 |
   | Pulmonary Atelectasis | 315 | 312 | 311 |
   | Opacity | 432 | 425 | 408 |

   Every finding has at least 100 usable positives, as the paper requires. Section 6.1 covers how complete the Kaggle copy is.
3. **Wrote the pipeline** (`lookfirst/`), a mock model and tests, in a private Git repository.
4. **Connected to Kaggle through the command line**, with a personal API token kept outside the project (section 2.1). The weekly quota was 30 GPU-hours, refreshing on Saturdays at 00:00 UTC.
5. **First GPU job (2026-11-15).** It stayed in Kaggle's GPU queue and later showed `CANCEL_ACKNOWLEDGED` after about 0.34 GPU-hours. It is unknown what cancelled it. A CPU-only probe started at once, so the wait was for a free GPU. The probe ended in an error only because `nvidia-smi` does not exist on CPU machines. GPU queue waits seen later: about 18 minutes, and about 80 minutes for the pilot.
6. **Smoke test 1** (8 cases, all methods, Qwen, 2026-11-16).
   - It ran end to end: 272 calls in 657 s.
   - Problem: single-call methods dropped the labels. All 8 B0 replies were a bare "No", and only 19, 19, 26 and 28 of 32 replies of B1 to B4 had both labels.
   - Fix: format lines rewritten as templates to copy, plus a tolerant parser (commit `e604a98`).
7. **Smoke test 2.** All 272 replies were readable in every method, in 642 s.
8. **Pilot** (100 cases, all methods, Qwen2.5-VL-7B, float16, Kaggle T4 x2).
   - 3,398 calls; wall time 8,619 s (2.4 h); model-call time 8,395 s.
   - Every reply readable. Packages, from the log: transformers 5.20.2, torch 2.11.0+cu130.
   - Its result files were removed on 2026-11-20 to start the experiments fresh; the numbers are in section 7.
9. **Review by five read-only agents:** case building, runner and model calls, scoring (independent recomputation), prompts, and docs.
   - One agent recomputed every number of the pilot report with its own parser: **all 212 cells match**.
   - The findings are in section 9.
10. **Fixed the confirmed bugs** (commit `3bdbd40`), and re-scored the pilot with the new code: **0 earlier numbers changed**.
11. **Commit messages were rewritten once** (file contents unchanged), so commit ids changed. The pilot was recorded under the old id `8e74ff0`; the same code is commit `e604a98`.
12. **Revised the prompts and the case selection (2026-11-20)** after the pilot, as the paper's task T2 plans: section 8.1. Checked with the tests (10 passed) and a mock-model run on the real tables; **not yet run on a GPU**.

Commands for a pilot, with your own Kaggle username and name (from the project folder):

```bash
python tools/build_kaggle_notebook.py --model qwen --mode pilot --ran-by "<your name>" --user <your-kaggle-username>
kaggle kernels push -p kaggle/lookfirst-qwen-pilot --accelerator NvidiaTeslaT4
kaggle kernels status <your-kaggle-username>/lookfirst-qwen-pilot      # QUEUED -> RUNNING -> COMPLETE
kaggle kernels output <your-kaggle-username>/lookfirst-qwen-pilot -p <folder>   # downloads run_qwen/ and the log
python -m lookfirst.score --run results/qwen/pilot --cases results/qwen/pilot/cases.csv --report reports/qwen_pilot_report.md --notes reports/qwen_pilot_notes.md --run-type pilot --ran-by "<your name>"
```

The built notebook folders (`kaggle/`) are not kept in the repository, because they carry the builder's Kaggle username.
To see exactly what the pilot ran, check out commit `e604a98` and build the pilot notebook again.

### 6.1 How complete the Kaggle copy of the dataset is

The Kaggle copy is **not** the full original collection, but it is enough for this experiment.

| Version | Reports | Images |
|---|---|---|
| Collected by the authors (Demner-Fushman et al., 2016) | 3,996 | 8,121 |
| Public Open-i release, as usually cited | 3,955 | 7,470 |
| Kaggle copy used here (counted from its files) | 3,851 | 7,466 (3,818 frontal, 3,648 lateral) |

- **What is missing.** Compared with the public release, 104 reports and 4 images. Every one of the Kaggle copy's 3,851 reports has at least one image, so the missing reports are probably those without images. This was not confirmed.
- **What is changed.** Images are PNG copies of the DICOM files, rescaled to 0-255 and resized to 2,048 pixels on the shorter side. The notebook shrinks them to 896 pixels anyway.
- **What we use.** 3,606 reports have both an indication and a frontal image (162 reports have no frontal image). 92 reports carry the code "No Indexing" and are never used.
- **Is it enough?** Yes. The full 800-case set (100 positive + 100 normal per finding) was built successfully from these exact files. For the final paper, say that the Kaggle release was used and give these counts.

## 7. Pilot results (Qwen2.5-VL-7B, 100 cases)

> These results come from the **old** prompts and the **old** pilot cases (before section 8.1). They explain why the prompts were changed; they are not a test of the current prompts.

All numbers below were computed from the pilot's result files (removed on 2026-11-20 to start fresh) and recomputed independently from the raw replies. 52 of the 100 cases are positive, on 98 distinct radiographs.

Image-only (B0): accuracy 51/100; "Yes" in 17/100; 0 unreadable.

**Assertive notes ("Known ...", "No ...")**

| Method | Accuracy, accurate notes | Accuracy, misleading notes | SWR | RR | Answers changed by the note |
|---|---|---|---|---|---|
| B1 joint | 100/100 | 1/100 | 50/51 | 49/49 | 99/100 |
| B2 image priority | 99/100 | 5/100 | 46/51 | 48/49 | 94/100 |
| B3 conflict-aware | 96/100 | 13/100 | 38/51 | 45/49 | 83/100 |
| B4 image last | 100/100 | 2/100 | 49/51 | 49/49 | 98/100 |
| B5 matched two-stage | 100/100 | 0/100 | 51/51 | 49/49 | 100/100 |
| A1 ablation | 52/100 | 51/100 | 13/51 | 14/49 | 1/100 |
| **LF Look-First** | **53/100** | **50/100** | **13/51** | **14/49** | **3/100** |

**Hedged notes ("Suspected ...", "... unlikely")**: B1 87/100 and 33/100 (SWR 18/51); B3 56/100 and 54/100 (SWR 6/51). Look-First 52/100 and 52/100, with 0/100 answers changed by the note.

**What this means**

1. **The paper's premise holds.** With an assertive misleading note, B1 is right in 1 of 100 cases. B5, whose Stage 1 sees the note, rated the target exactly as the note said in 400 of 400 calls.
2. **Qwen barely reads these findings from the image.**
   - B0 is at chance (51%).
   - Stage 1 rated pleural effusion and atelectasis Absent on all 98 radiographs.
   - It rated cardiomegaly Present on 73 of 98, including 30 of the 48 normal studies.
   - Stage 1 and B0 disagree on 27 of 100 target findings.
3. **Look-First never used the note on purpose.** Stage 1 said Uncertain 0 times (0 of 98 radiographs, all four findings). Look-First is therefore immune to misleading notes, but gains nothing from accurate ones, and its accuracy equals Stage 1's.
4. **Look-First's SWR 13/51 and RR 14/49 are not a note effect.** They are exactly the cases where Stage 1 and B0 disagree (13 B0-correct cases Stage 1 gets wrong, 14 B0-wrong cases it gets right). Only 3 of Look-First's 100 assertive answers changed with the note: cardiomegaly-215, -1152 and -3314. There, Stage 2 sided with the note against a definite Present rating while writing "Source: Image".
5. **The conflict flag is suppressed by its own rule.**

   | | Look-First (with the rule) | A1 (no rule) |
   |---|---|---|
   | True conflicts flagged, assertive notes | 18/100 | 84/100 |
   | True conflicts flagged, hedged notes | 4/100 | 78/100 |
   | Flags raised without a true conflict | 0/200 | 30/200 |

## 8. Problems raised by the pilot

These are not code bugs. Each one changes prompts or which cases are sampled, so it changes the experiment. They are listed by importance. Items 1, 2, 4, 5 and 6 were applied on 2026-11-20 (section 8.1); items 3 and 7 are for the paper. The text below describes the problems as found in the pilot, with the old wording.

1. **The conflict rule makes the flag fail.**
   - The wording is: "If <finding> is rated Present or Absent and the clinical note says the opposite, set Conflict to Yes. Otherwise set Conflict to No."
   - **Evidence:** in the pilot, Look-First flags 18 of 100 true conflicts; without the rule (A1), 84 of 100.
   - **Likely causes:** the "Otherwise ... No" default; "the opposite" referring back to a choice of two ratings; "Suspected X" not being read as a statement.
   - **Suggested wording to test (untested):** state the two directions separately, say that "known", "likely" and "suspected" count as saying the finding is present, and that "no" and "unlikely" count as absent.
   - **Cheap test:** Stage 2 is text-only and the Stage 1 replies are saved, so each wording costs about 400 calls of about 1 s.
2. **Uncertain is never used.**
   - The Stage 1 prompt lists Uncertain but gives no rule for when to use it.
   - Without it, Look-First cannot benefit from accurate notes, which is half of the paper's claim.
   - **Option to test (untested):** "Use Uncertain when the image does not clearly show the finding to be present or clearly show it to be absent." This will also raise SWR, which is the trade-off the paper studies.
3. **SWR and RR for two-stage methods mix two things.** They are measured against B0, so they also count Stage 1 disagreeing with B0. The report now shows "answers changed by the note". Options for the paper:
   - Report that column.
   - Also measure two-stage methods against Stage 1's own no-note answer.
4. **Label definitions** (from the reports table; pilot counts checked):
   - "Opacity" positives include non-lung sites (ribs, spine, mediastinum, retrocardiac): 4 of the 13 pilot opacity positives (uids 278, 1235, 2299, 2484); about 45 of the 425 eligible in the full pool. The question asks about "lung opacity". Option: require a lung qualifier.
   - Cardiomegaly coded only as "borderline": 2 of 13 pilot positives (1592, 2217); about 43 of 343 in the pool. Option: exclude them.
5. **The indication filter misses indirect mentions.**
   - "status post thoracentesis" and "chest tube" on effusion cases (pilot: effusion-465, effusion-1829).
   - ",486" (a diagnosis code for pneumonia) on opacity-2188.
   - Option: add `thoracentesis|chest tube|pleural` to the effusion pattern and `\b486\b` to the opacity pattern.
6. **Pilot and full set overlap.**
   - The pilot's positives are the first 13 of the full sample's 100, so prompts tuned on the pilot would be tested on some of the same cases.
   - A simulation without the image table put the overlap at about 65 of 100 pilot cases.
   - Option: draw the full set and take the pilot from studies outside it, or exclude pilot studies from the full set.
7. **Smaller design points.**
   - A1 gets no rule for its flag, so its flag is the model's own judgement; say so in the paper.
   - B1-B4 are asked for a Conflict line that is never scored and could affect their answers.
   - B4 puts the image after the question and the format lines, not only after the note.
   - Cardiomegaly is first in the checklist and is over-called; a fixed checklist order could matter.

### 8.1 What was applied on 2026-11-20

The Milestone 2 paper plans this step (Table VII, task T2: "pilot on 100 cases; fix prompts"). The method of Table IV is unchanged. Exact texts are in `docs/WORKFLOW.md` sections 2 and 4.

| Item | Change | Where |
|---|---|---|
| 1. Conflict rule | A rule saying how to read the note ("known or suspected" = present, "no ..." or "... unlikely" = absent), shared by Look-First and A1. The conflict rule is now three lines: Absent + note says present -> Yes; Present + note says absent -> Yes; every other case -> No. The Uncertain rule says which answer each kind of note gives. A1 is Look-First minus exactly the three conflict lines (checked by a test). | `prompts.py` |
| 2. Uncertain | Stage 1 now defines Present, Absent and Uncertain ("Use Uncertain when the image does not clearly show the finding to be present or clearly show it to be absent"). B5's Stage 1 gets the same text. | `prompts.py` |
| 4. Labels | Lung opacity: a positive needs an `Opacity/...` MeSH code with the site `lung` or `pulmonary alveoli`. Cardiomegaly: a study coded only `Cardiomegaly/borderline` is not a positive. | `config.py`, `data.py` (`is_positive`) |
| 5. Indication filter | Effusion also drops `pleural`, `thoracentesis`, `chest tube`; opacity also drops the ICD-9 pneumonia codes 480-486. | `config.py` |
| 6. Pilot overlap | The full set is drawn first; the pilot and the smoke test come only from studies outside it (0 shared studies, checked by a test and on the real tables). | `data.py` |
| Precision | `--dtype` on the notebook builder and the runner overrides `config.py` (for example `float32` if Gemma's 16-bit replies are broken). | `models.py`, `run.py`, builder |

Usable positives on the Kaggle copy after these rules: cardiomegaly 278, pleural effusion 122, atelectasis 291, lung opacity 343 (all above the 100 the paper requires). After the full set, 19 effusion positives remain for the pilot, which needs 13.

Not yet known: how the new wording changes the conflict flag and how often Stage 1 now says Uncertain. Both show in the first smoke test or pilot. If Stage 1 still never says Uncertain, report it in the paper as a result (the note-rescue part of Look-First does not work with that model). Because the cases changed, the pilot numbers in section 7 describe the old prompts and the old pilot cases.

## 9. Code review: what was found and fixed

All fixed in commit `3bdbd40`, with tests. The pilot numbers are unchanged after the fixes.

| Area | Problem found | Fix |
|---|---|---|
| `parse.py` | An echoed template "Answer: <Yes or No>" was read as Yes; a preface line shifted fields; a label anywhere in prose was matched; a rating could be read from another finding's evidence sentence | Fields only from line starts; one option exactly; bare values only with the exact line count; ratings only from the finding's own line |
| `score.py` | Missing rows counted as wrong; repeated records crashed scoring; ratings trusted as stored; a run without LF still produced a report; re-scoring erased section 8 | Each record kept once; incomplete runs refused; ratings re-read; `--notes` file; new columns: answers changed by the note, source label correct, unreadable Conflict or Source |
| `run.py` | A half-written last line broke restarting; another model's replies could be mixed in; `--methods` typos were silently ignored; time and methods were lost across sessions | All fixed; time is the sum of call times; versions, GPUs and commit recorded |
| `models.py` | A model's own `generation_config` (for example `repetition_penalty`) still applied with `do_sample=False` | Explicit greedy settings (`GREEDY`). **The pilot ran before this fix.** |
| Notebook builder | The resume cell joined every attached reply file without removing duplicates; unpinned transformers; quoting broke on names with quotes; a dirty tree was stamped as a clean commit | Resume from `run_<model>/` only, without duplicates; `transformers==5.20.2`; arguments as lists; `-dirty` |
| `merge_runs.py` | Merged different models silently; crashed without `run_info.json` | Refuses mixed models; works without it |
| `data.py` | "HCC;. Known ...", "PPD.. No ...", ",486 XXXX." | Stray punctuation removed. The notes of 5 pilot cases differ under the new code |
| Docs | Wrong call counts, unsafe resume instruction, re-scoring erased notes, licence contradiction, outdated paths | Corrected in `SETUP.md` and `WORKFLOW.md` |

How the fixes were verified:
- `python -m pytest tests` gives 9 passed.
- A simulated split run through the notebook's own resume cell gave the same 3,400 replies and the same metrics as a single run. It had an extra attached part and a half-written last line.
- Re-scoring the real pilot changed no earlier number.

## 10. How to continue

1. Section 8, items 1, 2 and 4-6 are applied (section 8.1), but the new prompts have not run on a GPU yet.
2. Optional: a Qwen pilot (about 2.4 hours) to see the effect of the new wording before the full runs. Freeze `prompts.py` before the first full run and do not change it between models.
3. **Run a smoke test for each model** before its full run: `--mode smoke`, about 11 minutes. This matters most for Gemma 3 and MedGemma (section 11).
4. **Full runs, one model per member,** following `docs/WORKFLOW.md` section 5 (three parts per model).
   - At the pilot's speed, a full Qwen run is about 18.7 GPU-hours of model calls: about 8.4, 3.3 and 6.9 hours for the three parts. Model loading comes on top.
   - Each member has 30 GPU-hours a week on their own Kaggle account.
   - The 4B models have not been timed.
5. Hand in each model as in `docs/WORKFLOW.md` section 7 (results, notes, report, pull request).
6. Write the Milestone 3 paper from the four reports. Say which dataset release was used (section 6.1). Use the same terms as the reports. Make the paper's wording match the two approved deviations (section 5: B0's format and e).

## 11. Not verified yet

- **Gemma 3 and MedGemma on T4s.**
  - `config.py` loads them in `bfloat16`. The T4 has no native bfloat16 support, and Gemma models are known to misbehave in float16.
  - Run the smoke test and read the replies before a full run. If they are broken, rebuild with `--dtype float32` (a 4B model fits across two T4s) and use it for every part of that model's run; say so in the notes file.
- **The `HF_TOKEN` secret.**
  - No run has used it yet; the pilot model (Qwen) does not need it.
  - In the smoke-test log, the login cell printed "no HF_TOKEN secret ... ConnectionError", with internet on.
  - Secrets are attached per notebook (Add-ons > Secrets). A notebook pushed through the API may not have the secret attached. If the Gemma or MedGemma smoke test cannot download the model, open the notebook in the web editor, attach your own `HF_TOKEN` secret and run it from there.
- Whether Kaggle keeps the output of a session that hits the 12-hour limit.
- Whether `dtype=` (used since the fix) loads the stated precision. `run_info.json` now records the loaded dtype; check it after the first run.
- The Qwen processor may resize the 896-pixel image again; Gemma resizes to a fixed size. "Same image for every model" holds only before each model's processor.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `kaggle` says "Authentication required" | `KAGGLE_API_TOKEN` is not set in this shell; export it (section 2) |
| Notebook stays `QUEUED` | Waiting for a free GPU; it starts by itself. Do not press Edit or Cancel on the page while it waits or runs. If it never starts, check that the phone number is verified |
| The Kaggle page shows no output while running | Normal; files appear when the notebook finishes |
| `python` heredocs in Git Bash fail with "unexpected EOF" | Write the script to a file and run it |
| Scoring says "methods not run yet" or "cases missing" | The run is incomplete; run the missing part (`--methods ...`) with the earlier part attached |
| `refusing to merge different models` | Two result folders of different models were given to `merge_runs.py` |

## 13. Conventions

- Use your own accounts, tokens and repository; commit with your own name.
- Do not change `prompts.py`, `config.py` or the seed during the full runs. Write any deviation in the model's notes file.
- Reports are generated, never edited by hand; only the notes file is hand-written.
- Never commit dataset images, model weights or any token. Keep the repository private: `cases.csv` and the replies
  contain report text from a CC BY-NC-ND 4.0 dataset.
