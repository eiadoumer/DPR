# Results

Every number in the paper, for all four models (Gemma 3 4B, MedGemma 1.5 4B, Qwen2.5-VL-7B, Lingshu-7B),
computed from the full runs (800 cases, 27,146 model calls per model, code version `b498ab4`).

| File | What it holds |
|---|---|
| `all_metrics.csv` | every metric for every model x note style x method, with counts and 95% Wilson intervals |
| `results.json` | everything in one machine-readable file, including run details, McNemar tests and the Acc(rho) crossovers |
| `tables.tex` | the paper's LaTeX tables (needs `tabularx`, `array` and a centred `Y` column type) |
| `figures/` | `fig_swr`, `fig_rho` and `fig_tradeoff`, as PDF (for LaTeX) and PNG (for slides and posters) |
| `scripts/` | `compute_results.py` builds the files above from the scored runs; `build_pack_pdf.py` builds a summary PDF |

## Reading `all_metrics.csv`

Columns: `model, note_style, method, metric, count, total, value, ci95_low, ci95_high`.

- `note_style` is `assertive`, `hedged`, or `none` (B0, which sees no note).
- `method` uses the code's keys. **`LF` is DPR**; the other keys are B0 to B5 and A1.
- `value` = `count / total`. For example, `swr` with count 53 and total 432 means 53 of the 432 correct
  image-only answers became wrong with a misleading note.

## Notes

- **Qwen** comes from its `metrics.json` only, so it has no paired McNemar tests in `results.json`.
  Gemma, MedGemma and Lingshu were scored from their raw replies.
- **The figures still say "Look-First"** in their legends, the method's earlier name. Rebuilding them with
  `scripts/compute_results.py` uses the new name.
- **Lingshu was scored with the parser fallbacks of pull request #1** (two reply formats Lingshu produces).
  Scoring Lingshu with the parser on `main` without them gives slightly different numbers; for the other three
  models the fallbacks change nothing.
- **The scripts need the raw runs**, which are not in this repository because they contain text derived from the
  IU X-ray dataset (CC BY-NC-ND 4.0). They expect the folder layout described at the top of `compute_results.py`.
