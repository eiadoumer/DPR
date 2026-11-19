# Handover: Look-First experiment (CSC 461, Milestone 3)

Written 2026-11-19. Read this first. It records everything done so far, from setup through the pilot run and the code review, in enough detail for another person or agent to continue without asking.

## 0. Status at a glance

| Item | State |
|---|---|
| Code (cases, prompts, runner, scorer, report, Kaggle notebook) | done, reviewed, 9 tests pass |
| Docs: `docs/SETUP.md`, `docs/WORKFLOW.md`, `reports/REPORT_TEMPLATE.md` | done, checked against the code |
| Validation run: Qwen2.5-VL-7B, 100-case pilot, all 8 methods | done; `reports/qwen_pilot_report.md` |
| Full runs (800 cases) of Gemma 3, MedGemma 1.5, Qwen2.5-VL, Lingshu | **not started** |
| Prompt and design decisions raised by the pilot (section 8) | **open, team must decide before the full runs** |
| Final paper (Milestone 3) | not started; the time plan in the Milestone 2 paper ends on Nov. 29, 2026 |

The pipeline works end to end. The pilot showed three things that matter more than any bug:
- The baselines follow the note almost completely.
- Qwen reads these findings from the image at about chance level.
- Look-First's Stage 1 never says "Uncertain", so the note never decides an answer.

Read section 7 before running anything else.

## 1. The project in one paragraph

The paper is `ML_Milestone_3/ML_Milstone_2.pdf`, the submitted Milestone 2. Its LaTeX source is on Overleaf, not in this folder.

Vision-language models answering yes/no questions about chest X-rays tend to follow a misleading clinical note. Look-First is a training-free, two-call protocol:
- **Stage 1** sees only the image and a fixed checklist, and rates each finding Present, Absent or Uncertain.
- **Stage 2** reads those ratings, the note and the question as text. It keeps definite ratings, takes the answer from the note only when the rating is Uncertain, and raises a conflict flag when the note contradicts a definite rating.

It is compared with six baselines (B0-B5) and one ablation (A1) on four models: two general models and their medical versions. All runs use the Indiana University chest X-ray collection. The metrics are:
- **SWR (switch-to-wrong rate):** the harm of misleading notes.
- **RR (rescue rate):** the benefit of accurate notes.
- **Acc(rho):** expected accuracy when a share rho of notes is misleading.
- **Conflict-flag precision, recall and F1.**

## 2. Where everything is

| What | Where |
|---|---|
| Code repository (private) | https://github.com/eiadoumer/look-first, branch `main` |
| Local clone | `C:\Users\eiado\Desktop\VLLM_Research_CSC461\ML_Milestone_3\look-first` |
| Submitted Milestone 2 paper | `C:\Users\eiado\Desktop\VLLM_Research_CSC461\ML_Milestone_3\ML_Milstone_2.pdf` |
| Fig. 1 source and the bibliography | `C:\Users\eiado\Desktop\VLLM_Research_CSC461\ML_Milstone_2\Figures\`, `...\ML_Milstone_2\ref.bib` |
| Papers cited | `C:\Users\eiado\Desktop\VLLM_Research_CSC461\Papers\` |
| Kaggle API key (secret, never print or commit) | `C:\Users\eiado\Desktop\VLLM_Research_CSC461\Code\Kaggle\kaggle.json` (outside the repo) |
| Kaggle account | username `eiadoumer` |
| Kaggle notebooks made so far | `eiadoumer/lookfirst-qwen-smoke` (versions 1-4), `eiadoumer/lookfirst-qwen-pilot` (version 1), `eiadoumer/lookfirst-queue-test` (a CPU probe, can be deleted) |
| Kaggle dataset | `raddar/chest-xrays-indiana-university` |
| Hugging Face token | stored by the user as a Kaggle secret named `HF_TOKEN`. Not yet used by any run (section 11) |
| GitHub CLI | `gh`, logged in as `eiadoumer` |

### The Kaggle key file and how to use it

`kaggle.json` is not the classic `{"username", "key"}` file. It is a JSON **list** with one object, `[{"key": "KGAT_..."}]`, which is the new-style Kaggle API token. Kaggle CLI 2.2.5 reads it from the environment variable `KAGGLE_API_TOKEN`. In Git Bash:

```bash
export KAGGLE_API_TOKEN="$(python -c "import json; print(json.load(open('C:/Users/eiado/Desktop/VLLM_Research_CSC461/Code/Kaggle/kaggle.json', encoding='utf-8-sig'))[0]['key'])")"
python -m kaggle quota          # check that it works and how many GPU hours are left
```

Never echo the variable, never write the token into a file inside the repo, and never paste it into a prompt or a log. `.gitignore` excludes `kaggle.json`, `*token*.txt` and `.env`.

## 3. Local machine facts

- Windows 11, Git Bash and PowerShell, Python 3.12.4, MiKTeX for LaTeX.
- The laptop GPU is an NVIDIA GeForce MX550 with 2 GB, which is far too small for these models. **Nothing runs locally except tests, case building, notebook building and scoring.**
- Locally installed: `kaggle` 2.2.5, `pandas` 2.2.2, `transformers` 4.43.4 (only imported by tests that do not load models), `pytest`.
- Ollama is installed but was **rejected** for this project (section 5).

## 4. Repository layout

```
look-first/
  README.md                     links to the four docs
  requirements.txt              local needs: pandas, pytest, kaggle
  .gitignore                    secrets, images, zips, local case files
  lookfirst/
    config.py                   models, findings, sample sizes, token limits, method names
    data.py                     builds cases.csv (cases + 4 notes each) from the IU tables
    prompts.py                  the exact prompt text of every method (frozen after the pilot)
    models.py                   HFModel (Transformers, greedy) and MockModel (for tests)
    run.py                      runs the methods, appends every reply to generations.jsonl, resumable
    parse.py                    reads "Answer/Conflict/Source" and Stage 1 ratings from replies
    score.py                    metrics.json + the Markdown report from the template
  tools/
    build_kaggle_notebook.py    packs lookfirst/ + template into one self-contained Kaggle notebook
    merge_runs.py               joins result folders of a split run (same model only)
  tests/test_pipeline.py        9 tests: notes, parsing, prompts, a full mock run, split/resume, merge
  docs/
    SETUP.md                    one-page setup for every member
    WORKFLOW.md                 the procedure, all prompts, scoring rules
    HANDOVER.md                 this file
  reports/
    REPORT_TEMPLATE.md          the one report format used for every model
    qwen_pilot_report.md        generated report of the pilot
    qwen_pilot_notes.md         section 8 of that report (hand-written, read by score.py --notes)
  results/qwen/pilot/           cases.csv, generations.jsonl (3,398 replies), metrics.json, run_info.json
  kaggle/lookfirst-qwen-*/      the exact notebooks that ran on Kaggle (smoke test and pilot)
```

## 5. Decisions taken, and why

| Decision | Reason |
|---|---|
| Run on **Kaggle, GPU T4 x2**, with Hugging Face Transformers | The submitted paper says so. The laptop has 2 GB of GPU memory. Two T4s (32 GB) hold the 7B models in 16-bit with `device_map="auto"`. |
| **Not Ollama** | Considered and rejected. MedGemma 1.5 and Lingshu are not in Ollama's official library. Ollama's default downloads are 4-bit, which would contradict the paper's "16-bit weights" and confound the general-vs-medical comparison. |
| **Not Colab** for full runs | The free tier has one T4 (about 15 GB), so the 7B models would have to be compressed. Colab is fine for prompt tests on the 4B models. |
| Dataset from the **Kaggle copy** `raddar/chest-xrays-indiana-university` | It can be attached to a notebook directly, and it has `indiana_reports.csv` (3,851 studies) and `indiana_projections.csv` (7,466 images: 3,818 frontal, 3,648 lateral). The Hugging Face mirror `ykumards/open-i` was used only to explore the tables (its 3,851 reports match). |
| Positive = exact `;`-separated term in `Problems`; negative = `MeSH` exactly `normal` | The labels are coded by hand, as the paper states. 1,379 studies are `normal`. |
| Drop a study for a finding if its own indication already mentions the finding | Enforces the paper's assumption (iii): each note makes one statement about the finding. |
| Note templates: Known / Suspected / No / ... unlikely | The paper gives "known" and "suspected" for present. The absent wordings were chosen here. |
| 100 positive + 100 normal per finding (full, 800 cases); 13 + 12 per finding (pilot, 100 cases); 1 + 1 (smoke, 8 cases); seed 461 | Full size is in the paper's Table III. |
| B0 replies with `Answer` only, not `Answer` + `Conflict` | B0 sees no note, so a conflict field has no meaning. Approved by the user. |
| Stage 1 error e counts only wrong Present/Absent ratings, and Uncertain is reported separately | An Uncertain rating is not a misreading. Approved by the user. |
| Every reply format is written as a template to copy ("Answer: <Yes or No>") | The first smoke test showed models dropping the labels (section 6, step 7). |
| Greedy decoding with explicit settings (`GREEDY` in `models.py`) and `transformers==5.20.2` pinned | Same decoding and library for every model and member. Added after the pilot (section 9). |
| Section 8 of each report lives in `reports/<model>_notes.md` | Re-scoring rewrites the report; the notes file keeps the hand-written part. |
| Repo **private** | `cases.csv` and the replies contain report text from a CC BY-NC-ND 4.0 dataset. |
| **No AI attribution** in commits or pull requests | The user asked for this on 2026-11-19. All earlier commits were rewritten to remove the lines (section 6, step 12). Commit as `Eiad Oumer <eiadoumer14@gmail.com>` with plain messages. |

## 6. What was done, step by step

1. **Read the submitted Milestone 2 PDF** and listed what Milestone 3 needs: four models, the dataset, eight methods, metrics, and a time plan ending Nov. 29.
2. **Cleaned up old Milestone 2 folders.** The user approved; files went to the Recycle Bin. Removed: `progress___/`, the LaTeX build files, an outdated `main.pdf`, and later the outdated local `main.tex` (the final source is on Overleaf).
3. **Explored the dataset** through the Hugging Face mirror (text columns only). Counts on the reports table, before requiring a frontal image:
   - 3,765 studies have an indication.
   - 1,326 of the normal studies have an indication.

   Positives per finding:

   | Finding (`Problems` term) | Positive studies | With an indication | After dropping indications that mention the finding |
   |---|---|---|---|
   | Cardiomegaly | 345 | 343 | 343 |
   | Pleural Effusion | 149 | 145 | 138 |
   | Pulmonary Atelectasis | 315 | 312 | 311 |
   | Opacity | 432 | 425 | 408 |

   Every finding has at least 100 usable positives, as the paper requires.
4. **Wrote the pipeline** (`lookfirst/`), a mock model and tests. Created the private GitHub repo.
5. **Kaggle access.** The user put the key in `Code/Kaggle/kaggle.json`. It turned out to be a new-style token (section 2) and works through `KAGGLE_API_TOKEN`. The quota showed 30 GPU-hours per week, refreshing on Saturdays at 00:00 UTC.
6. **First GPU job (2026-11-15).** It stayed in Kaggle's GPU queue and later showed `CANCEL_ACKNOWLEDGED` after about 0.34 GPU-hours. Who cancelled it is unknown. A CPU-only probe (`lookfirst-queue-test`) started at once, so the wait was for a free GPU. It ended in an error only because `nvidia-smi` does not exist on CPU machines. GPU queue waits seen later: about 18 minutes, and about 80 minutes for the pilot.
7. **Smoke test 1** (8 cases, all methods, Qwen, 2026-11-16).
   - It ran end to end: 272 calls in 657 s.
   - Problem: single-call methods dropped the labels. All 8 B0 replies were a bare "No", and only 19, 19, 26 and 28 of 32 replies of B1 to B4 had both labels.
   - Fix: format lines rewritten as templates to copy, plus a tolerant parser (commit `e604a98`).
8. **Smoke test 2.** All 272 replies were readable in every method, in 642 s.
9. **Pilot** (100 cases, all methods, Qwen2.5-VL-7B, float16, Kaggle T4 x2).
   - 3,398 calls; wall time 8,619 s (2.4 h); model-call time 8,395 s.
   - Every reply readable. Packages, from the log: transformers 5.20.2, torch 2.11.0+cu130.
   - Results: `results/qwen/pilot/` and `reports/qwen_pilot_report.md`.
10. **Review by five read-only agents:** case building, runner and model calls, scoring (independent recomputation), prompts, and docs.
    - One agent recomputed every number of the pilot report with its own parser: **all 212 cells match**.
    - The findings are in section 9.
11. **Fixed the confirmed bugs** (commit `3bdbd40`), and re-scored the pilot with the new code: **0 earlier numbers changed**.
12. **Removed the AI co-author lines from all commits** with `git filter-branch --msg-filter` and force-pushed. File contents were unchanged.
    - All commit hashes changed. The pilot was recorded as `8e74ff0`, which is now `e604a98` (same files).
    - A local branch `backup-before-rewrite` keeps the old history. It was never pushed and can be deleted.

Commands used for the pilot (from the repo folder, with `KAGGLE_API_TOKEN` set):

```bash
python tools/build_kaggle_notebook.py --model qwen --mode pilot --ran-by "Eiad Oumer" --user eiadoumer
python -m kaggle kernels push -p kaggle/lookfirst-qwen-pilot --accelerator NvidiaTeslaT4
python -m kaggle kernels status eiadoumer/lookfirst-qwen-pilot      # QUEUED -> RUNNING -> COMPLETE
python -m kaggle kernels output eiadoumer/lookfirst-qwen-pilot -p <folder>   # downloads run_qwen/ and the log
python -m lookfirst.score --run results/qwen/pilot --cases results/qwen/pilot/cases.csv --report reports/qwen_pilot_report.md --notes reports/qwen_pilot_notes.md --run-type pilot --ran-by "Eiad Oumer" --hardware "Tesla T4 + Tesla T4" --commit e604a98
```

## 7. Pilot results (Qwen2.5-VL-7B, 100 cases)

All numbers below come from `results/qwen/pilot/metrics.json` and were recomputed independently. 52 of the 100 cases are positive, on 98 distinct radiographs.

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

## 8. Open problems: the team must decide before the full runs

These are not code bugs. Each one changes prompts or which cases are sampled, so it changes the experiment. They are listed by importance. Prompts must be frozen before the full runs, and any change must be tested on the pilot again.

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

1. **Decide section 8, items 1 and 2** (the prompt wording). Test any new wording on the pilot.
   - Stage 2 only: reuse `results/qwen/pilot` Stage 1 replies. This needs a small script or a `--methods LF,A1` run with a new prompt.
   - Stage 1 wording: a new pilot run.
   - Then freeze `prompts.py` and commit.
2. **Decide section 8, items 4-6** (labels, filter, overlap), change `config.py` and `data.py` if needed, and add tests.
3. **Run a smoke test for each model** before its full run: `--mode smoke`, about 11 minutes. This matters most for Gemma 3 and MedGemma (section 11).
4. **Full runs, one model per member,** following `docs/WORKFLOW.md` section 5 (three parts per model).
   - At the pilot's speed, a full Qwen run is about 18.7 GPU-hours of model calls: about 8.4, 3.3 and 6.9 hours for the three parts. Model loading comes on top.
   - Each member has 30 GPU-hours a week on their own Kaggle account.
   - The 4B models have not been timed.
5. Hand in each model as in `docs/WORKFLOW.md` section 7 (results, notes, report, pull request).
6. Write the Milestone 3 paper from the four reports. Use the same terms as the reports. Make the paper's wording match the two approved deviations (section 5: B0's format and e).

## 11. Not verified yet

- **Gemma 3 and MedGemma on T4s.**
  - `config.py` loads them in `bfloat16`. The T4 has no native bfloat16 support, and Gemma models are known to misbehave in float16.
  - Run the smoke test and read the replies before a full run. If they are broken, try `float32`: a 4B model fits across two T4s.
- **The `HF_TOKEN` secret.**
  - The user added it on Kaggle, but no run has used it yet.
  - In the smoke-test log, the login cell printed "no HF_TOKEN secret ... ConnectionError", with internet on.
  - Secrets are attached per notebook (Add-ons > Secrets). A notebook pushed through the API may not have the secret attached. If the Gemma or MedGemma smoke test cannot download the model, attach the secret in the web editor and run it from there.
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

- Commit as `Eiad Oumer <eiadoumer14@gmail.com>`, with plain messages and no AI attribution lines.
- Do not change `prompts.py`, `config.py` or the seed during the full runs. Write any deviation in the model's notes file.
- Reports are generated, never edited by hand; only the notes file is hand-written.
- Never commit dataset images, model weights or any token. The repo stays private.
