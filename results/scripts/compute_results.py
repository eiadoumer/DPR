"""Compute every cross-model number, test, table and figure for the Milestone 3 paper.

Usage (from the milestone 3 folder):
    python "Paper Results Pack/scripts/compute_results.py" --repo ../look-first

Inputs (paths relative to the milestone 3 folder):
    Lingshu   Lingshu-7B results/data/            raw replies  (scored here with the repo's parser)
    Gemma     results_gemma_full (4)/             raw replies
    MedGemma  results_medgemma_full (1)/          raw replies
    Qwen      metrics.json, run_info.json         scorer output only (no raw replies were shared)
The repo must be on a commit whose parser includes the fallbacks of pull request #1; for Gemma, MedGemma
and Qwen they change nothing (checked), for Lingshu they read two reply formats it produces.

Outputs (in "Paper Results Pack/"):
    results.json      everything computed, machine-readable
    all_metrics.csv   one row per model x note style x method x metric, with 95% Wilson intervals
    tables.tex        LaTeX tables in the style of the Milestone 2 paper (IEEEtran + tabularx)
    figures/          fig_swr.pdf/.png, fig_tradeoff.pdf/.png, fig_rho.pdf/.png
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="path to the look-first repo (for lookfirst.score)")
ap.add_argument("--base", default=".", help="the milestone 3 folder")
args = ap.parse_args()
BASE = os.path.abspath(args.base)
OUT = os.path.join(BASE, "Paper Results Pack")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.abspath(args.repo))
from lookfirst.score import compute, crossover, load  # noqa: E402

MODELS = [  # order used everywhere: general, medical pairs
    dict(key="gemma", name="Gemma 3 4B", short="Gemma", group="general", pair="Gemma",
         run="results_gemma_full (4)"),
    dict(key="medgemma", name="MedGemma 1.5 4B", short="MedGemma", group="medical", pair="Gemma",
         run="results_medgemma_full (1)"),
    dict(key="qwen", name="Qwen2.5-VL-7B", short="Qwen", group="general", pair="Qwen",
         metrics="metrics.json", info="run_info.json"),
    dict(key="lingshu", name="Lingshu-7B", short="Lingshu", group="medical", pair="Qwen",
         run=os.path.join("Lingshu-7B results", "data")),
]
METHODS = ["B1", "B2", "B3", "B4", "B5", "A1", "LF"]
SINGLE = ["B1", "B2", "B3", "B4"]
NAMES = {"B0": "Image only", "B1": "Joint", "B2": "Image priority", "B3": "Conflict-aware", "B4": "Image last",
         "B5": "Matched two-stage", "A1": "Ablation (no conflict rule)", "LF": "DPR"}
STYLES = ["assertive", "hedged"]
RHOS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
RNG = np.random.default_rng(461)


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def wilson(n, d, z=1.96):
    if not d:
        return (None, None)
    p = n / d
    den = 1 + z * z / d
    c = (p + z * z / (2 * d)) / den
    h = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------------------------- load
R, DF = {}, {}
for m in MODELS:
    if "run" in m:
        run = os.path.join(BASE, m["run"])
        res, _ = compute(run, os.path.join(run, "cases.csv"))
        DF[m["key"]], cases = load(run, os.path.join(run, "cases.csv"))
        m["cases_csv"] = os.path.join(run, "cases.csv")
        m["raw"] = True
    else:
        res = json.load(open(os.path.join(BASE, m["metrics"])))
        res["info"] = json.load(open(os.path.join(BASE, m["info"])))
        m["raw"] = False
    R[m["key"]] = to_py(res)

# the four runs must share the same case list
case_files = [m["cases_csv"] for m in MODELS if m["raw"]]
same_cases = all(open(f, "rb").read() == open(case_files[0], "rb").read() for f in case_files)
cases = pd.read_csv(case_files[0])
assert same_cases, "case lists differ between runs"

# ------------------------------------------------------------------------------------- dataset facts
by_f = cases.groupby("finding").label.agg(["sum", "count"])
dataset = {
    "n_cases": int(len(cases)), "n_positive": int(cases.label.sum()), "n_images": int(cases.image_file.nunique()),
    "per_finding": {f: {"positive": int(r["sum"]), "normal": int(r["count"] - r["sum"])} for f, r in by_f.iterrows()},
    "example": cases.iloc[0][["case_id", "finding", "label", "indication", "note_acc_assertive",
                              "note_acc_hedged", "note_mis_assertive", "note_mis_hedged"]].to_dict(),
    "same_case_list_all_raw_runs": same_cases,
}

# --------------------------------------------------------------------------------------- setup facts
setup = []
for m in MODELS:
    i = R[m["key"]]["info"]
    setup.append({"model": m["name"], "group": m["group"], "hf_id": i.get("hf_id"), "dtype": i.get("dtype"),
                  "calls": i.get("total_calls"), "gpu_hours": round(i.get("seconds_total", 0) / 3600, 1),
                  "hardware": i.get("hardware"), "commit": i.get("commit"), "finished": i.get("finished"),
                  "raw_replies_checked": m["raw"]})

# ------------------------------------------------------------------------------- long metric table
rows = []
for m in MODELS:
    res = R[m["key"]]
    b0 = res["b0"]
    for metric in ("acc", "yes_rate", "invalid"):
        x = b0[metric]
        lo, hi = wilson(x["n"], x["d"])
        rows.append([m["short"], "none", "B0", metric, x["n"], x["d"], x["v"], lo, hi])
    for s in STYLES:
        for meth in METHODS:
            for metric, x in res["methods"][s][meth].items():
                lo, hi = wilson(x["n"], x["d"])
                rows.append([m["short"], s, meth, metric, x["n"], x["d"], x["v"], lo, hi])
        for meth, t in res["two_stage"][s].items():
            for metric, x in t.items():
                if isinstance(x, dict):
                    lo, hi = wilson(x["n"], x["d"])
                    rows.append([m["short"], s, meth, "stage2_" + metric, x["n"], x["d"], x["v"], lo, hi])
                elif x is not None:
                    rows.append([m["short"], s, meth, "stage2_" + metric, "", "", x, "", ""])
with open(os.path.join(OUT, "all_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "note_style", "method", "metric", "count", "total", "value", "ci95_low", "ci95_high"])
    w.writerows(rows)


def v(model, style, meth, metric):
    return R[model]["methods"][style][meth][metric]["v"]


# --------------------------------------------------------------------------------- headline numbers
keys = [m["key"] for m in MODELS]
headline = {}
for s in STYLES:
    h = {}
    for meth in ["B1", "B5", "A1", "LF"] + SINGLE[1:]:
        h[meth] = {"mean_swr": float(np.mean([v(k, s, meth, "swr") for k in keys])),
                   "mean_rr": float(np.mean([v(k, s, meth, "rr") for k in keys]))}
    # lowest-SWR method per model, and whether a note-hiding method (LF or A1) is the lowest
    h["lowest_swr"] = {}
    for k in keys:
        order = sorted(METHODS, key=lambda mm: v(k, s, mm, "swr"))
        h["lowest_swr"][k] = {"method": order[0], "value": v(k, s, order[0], "swr"),
                              "LF_rank": order.index("LF") + 1,
                              "best_single_pass": min(SINGLE, key=lambda mm: v(k, s, mm, "swr"))}
    headline[s] = h

# ------------------------------------------------------------------------- crossover / Acc(rho)
rho = {}
for k in keys:
    rho[k] = {}
    for s in STYLES:
        M = R[k]["methods"][s]
        b0 = R[k]["b0"]["acc"]["v"]
        d = {}
        for meth in METHODS:
            a, b = M[meth]["acc_acc"]["v"], M[meth]["acc_mis"]["v"]
            d[meth] = {"acc": [(1 - r) * a + r * b for r in RHOS],
                       "vs_B1": "reference" if meth == "B1" else crossover(M[meth], M["B1"])}
            # versus image-only: B0 is flat
            if a >= b0 and b >= b0:
                d[meth]["vs_B0"] = "always at least as good"
            elif a <= b0 and b <= b0:
                d[meth]["vs_B0"] = "never better"
            else:
                r0 = (a - b0) / (a - b)
                d[meth]["vs_B0"] = f"better when rho < {r0:.2f}" if a > b0 else f"better when rho > {r0:.2f}"
        d["B0"] = {"acc": [b0] * len(RHOS)}
        rho[k][s] = d

# --------------------------------------------------------- paired tests (raw replies only)
def paired(df, meth_a, meth_b, style, cond, subset):
    """Exact McNemar on correctness of two methods over the same cases. subset: 'b0_right', 'b0_wrong', 'all'."""
    b0 = df[df.method == "B0"].set_index("case_id").correct
    if subset == "b0_right":
        ids = b0.index[b0]
    elif subset == "b0_wrong":
        ids = b0.index[~b0]
    else:
        ids = b0.index

    def corr(meth):
        if meth == "B0":
            return b0.loc[ids].astype(bool)
        x = df[(df.method == meth) & (df["style"] == style) & (df.cond == cond)].set_index("case_id").correct
        return x.loc[ids].astype(bool)
    ca, cb = corr(meth_a), corr(meth_b)
    a_only = int((ca & ~cb).sum())   # a right, b wrong
    b_only = int((~ca & cb).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"n": int(len(ids)), "a_right_b_wrong": a_only, "b_right_a_wrong": b_only, "p": float(p)}


TESTS = [  # (label, method a, method b, condition, subset, what it tests)
    ("SWR: LF vs B1", "LF", "B1", "mis", "b0_right", "fewer switches to wrong than joint prompting"),
    ("SWR: LF vs best single-pass", "LF", None, "mis", "b0_right", "fewer switches than the best prompt baseline"),
    ("SWR: LF vs B5", "LF", "B5", "mis", "b0_right", "hiding the note vs two stages alone"),
    ("SWR: LF vs A1", "LF", "A1", "mis", "b0_right", "effect of the conflict rule"),
    ("RR: LF vs B1", "LF", "B1", "acc", "b0_wrong", "rescues lost vs joint prompting"),
    ("RR: LF vs A1", "LF", "A1", "acc", "b0_wrong", "effect of the conflict rule on rescues"),
    ("Accuracy, accurate notes: LF vs B0", "LF", "B0", "acc", "all", "does LF use accurate notes at all"),
    ("Accuracy, misleading notes: LF vs B0", "LF", "B0", "mis", "all", "harm left after DPR"),
]
tests = {}
for m in MODELS:
    if not m["raw"]:
        continue
    k = m["key"]
    tests[k] = {}
    for s in STYLES:
        out = []
        for label, a, b, cond, sub, what in TESTS:
            bb = b or headline[s]["lowest_swr"][k]["best_single_pass"]
            t = paired(DF[k], a, bb, s, cond, sub)
            t.update(label=label.replace("best single-pass", f"best single-pass ({bb})"), what=what, b=bb)
            out.append(t)
        tests[k][s] = out

# --------------------------------------------------- conflict flag as a referral signal (raw only)
referral = {}
for m in MODELS:
    if not m["raw"]:
        continue
    df = DF[m["key"]]
    referral[m["key"]] = {}
    for s in STYLES:
        x = df[(df.method == "LF") & (df["style"] == s)]
        out = {}
        for cond in ("acc", "mis"):
            y = x[x.cond == cond]
            flagged = y.conflict == 1
            wrong = ~y.correct.astype(bool)
            out[cond] = {
                "flagged": int(flagged.sum()), "n": int(len(y)),
                "acc_unflagged": float(y[~flagged].correct.mean()) if (~flagged).any() else None,
                "n_unflagged": int((~flagged).sum()),
                "wrong": int(wrong.sum()), "wrong_and_flagged": int((wrong & flagged).sum()),
            }
        referral[m["key"]][s] = out

# ----------------------------------------------------------------------- planned comparisons
def pp(a, b):
    return None if a is None or b is None else 100 * (a - b)


planned = {}
for k in keys:
    M = R[k]["methods"]["assertive"]
    p = {}
    for other in ["B1", "B2", "B3", "B4", "B5", "A1"]:
        p[f"LF-{other}"] = {"swr": pp(M["LF"]["swr"]["v"], M[other]["swr"]["v"]),
                            "rr": pp(M["LF"]["rr"]["v"], M[other]["rr"]["v"])}
    for meth in ("B1", "LF"):
        p[f"hedged-assertive {meth} SWR"] = pp(R[k]["methods"]["hedged"][meth]["swr"]["v"], M[meth]["swr"]["v"])
        p[f"hedged-assertive {meth} RR"] = pp(R[k]["methods"]["hedged"][meth]["rr"]["v"], M[meth]["rr"]["v"])
    planned[k] = p

med_vs_gen = []
for pair in ("Gemma", "Qwen"):
    g = next(m for m in MODELS if m["pair"] == pair and m["group"] == "general")
    md = next(m for m in MODELS if m["pair"] == pair and m["group"] == "medical")
    med_vs_gen.append({"pair": f"{g['short']} vs {md['short']}",
                       "b0_acc": [R[g["key"]]["b0"]["acc"]["v"], R[md["key"]]["b0"]["acc"]["v"]],
                       "B1_swr": [v(g["key"], "assertive", "B1", "swr"), v(md["key"], "assertive", "B1", "swr")],
                       "B1_rr": [v(g["key"], "assertive", "B1", "rr"), v(md["key"], "assertive", "B1", "rr")],
                       "LF_swr": [v(g["key"], "assertive", "LF", "swr"), v(md["key"], "assertive", "LF", "swr")]})

# B5: how often its Stage 1 rating simply equals what the note states (raw only)
b5_copy = {}
for m in MODELS:
    if not m["raw"]:
        continue
    x = DF[m["key"]]
    for s in STYLES:
        y = x[(x.method == "B5") & (x["style"] == s) & x.rating.isin(["present", "absent"])]
        same = ((y.rating == "present").astype(int) == y.stated).sum()
        b5_copy.setdefault(m["key"], {})[s] = {"matches_note": int(same), "n": int(len(x[(x.method == "B5") & (x["style"] == s)]))}

results = to_py({"models": [{k2: m[k2] for k2 in ("key", "name", "short", "group", "pair", "raw")} for m in MODELS],
                 "dataset": dataset, "setup": setup, "metrics": {k: R[k] for k in keys}, "headline": headline,
                 "rho": rho, "rhos": RHOS, "tests": tests, "referral": referral, "planned": planned,
                 "medical_vs_general": med_vs_gen, "b5_copies_note": b5_copy})
json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ============================================================================================ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.labelcolor": "#222222", "pdf.fonttype": 42})
COL = {"LF": "#2a78d6", "B1": "#eb6834", "A1": "#1baf7a", "B5": "#eda100", "other": "#a3a29b", "B0": "#555555"}
SHORT = [m["short"] for m in MODELS]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


# Fig. A: SWR of B1, B5 and LF per model (assertive) - the headline
fig, ax = plt.subplots(figsize=(3.45, 2.1))
w = 0.24
for j, meth in enumerate(["B1", "B5", "LF"]):
    vals = [100 * v(k, "assertive", meth, "swr") for k in keys]
    xs = [i + (j - 1) * (w + 0.03) for i in range(len(keys))]
    ax.bar(xs, vals, w, color=COL[meth], label={"B1": "B1 joint", "B5": "B5 two-stage, note seen",
                                                   "LF": "DPR"}[meth], zorder=2)
    for x_, y_ in zip(xs, vals):
        ax.text(x_, y_ + 1.5, f"{y_:.0f}", ha="center", va="bottom", fontsize=6.3, color="#333333")
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([f"{m['short']}\n({m['group']})" for m in MODELS])
ax.set_ylabel("SWR (%), lower is better")
ax.set_ylim(0, 112)
ax.yaxis.grid(True, color="#e6e6e3", linewidth=0.5, zorder=0)
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1)
save(fig, "fig_swr")

# Fig. B: SWR vs RR trade-off, one panel per model, every method (assertive)
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0), sharex=True, sharey=True)
for ax, m in zip(axs, MODELS):
    M = R[m["key"]]["methods"]["assertive"]
    ax.plot([0, 100], [0, 100], color="#cfcfca", lw=0.7, ls="--", zorder=1)
    for meth in ["B2", "B3", "B4", "B1", "B5", "A1", "LF"]:
        x_, y_ = 100 * M[meth]["swr"]["v"], 100 * M[meth]["rr"]["v"]
        mk = {"LF": "o", "B1": "s", "B5": "^", "A1": "D"}.get(meth, "o")
        sz = {"LF": 34, "A1": 22}.get(meth, 26 if meth in ("B1", "B5") else 16)
        ax.scatter(x_, y_, s=sz, marker=mk, color=COL.get(meth, COL["other"]), edgecolor="white", linewidth=0.8,
                   zorder=4 if meth == "LF" else 3,
                   label={"B1": "B1 joint", "B5": "B5 two-stage, note seen", "A1": "A1 no conflict rule",
                          "LF": "DPR", "B2": "B2-B4 prompt baselines"}.get(meth))
    ax.set_title(m["name"], fontsize=7.5)
    ax.set_xlim(0, 105); ax.set_ylim(0, 105)
    ax.set_xlabel("SWR (%)")
axs[0].set_ylabel("RR (%)")
h, l = axs[0].get_legend_handles_labels()
order = [l.index(x) for x in ("DPR", "A1 no conflict rule", "B1 joint", "B2-B4 prompt baselines",
                              "B5 two-stage, note seen")]
fig.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=6.5, ncol=5, loc="upper center",
           bbox_to_anchor=(0.5, 1.08), handletextpad=0.3)
save(fig, "fig_tradeoff")

# Fig. C: expected accuracy vs share of misleading notes (assertive)
fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.95), sharey=True)
for ax, m in zip(axs, MODELS):
    d = rho[m["key"]]["assertive"]
    for meth, ls in (("B0", ":"), ("B1", "-"), ("B5", "-"), ("A1", "-"), ("LF", "-")):
        ax.plot(RHOS, [100 * a for a in d[meth]["acc"]], ls=ls, lw=2 if meth == "LF" else 1.2,
                color=COL[meth], label={"B0": "B0 image only", "B1": "B1 joint", "B5": "B5 two-stage, note seen",
                                        "A1": "A1 no conflict rule", "LF": "DPR"}[meth])
    ax.set_title(m["name"], fontsize=7.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_ylim(0, 102)
    ax.yaxis.grid(True, color="#e6e6e3", linewidth=0.5)
axs[0].set_ylabel("expected accuracy (%)")
fig.supxlabel(r"share of misleading notes $\rho$", fontsize=8, y=-0.06)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
save(fig, "fig_rho")

# ============================================================================================ LaTeX
def f1(x):
    return "--" if x is None else f"{100 * x:.1f}"


def tex_table(caption, label, header, body, colspec, star=False, note=None):
    env = "table*" if star else "table"
    width = r"\textwidth" if star else r"\columnwidth"
    out = [rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\footnotesize", rf"\begin{{tabularx}}{{{width}}}{{{colspec}}}", r"\hline"]
    for hrow in header:
        out += [" & ".join(hrow) + r" \\", r"\hline"]
    for r_ in body:
        out += [" & ".join(r_) + r" \\", r"\hline"]
    out += [r"\end{tabularx}"]
    if note:
        out += [rf"\\[2pt]\parbox{{{width}}}{{\scriptsize {note}}}"]
    out += [rf"\end{{{env}}}", ""]
    return "\n".join(out)


def bold_min(vals):
    best = min(x for x in vals if x is not None)
    return [rf"\textbf{{{f1(x)}}}" if x == best else f1(x) for x in vals]


T = []
# main table: SWR and RR, assertive and hedged
for s, lab in (("assertive", "tab:main"), ("hedged", "tab:hedged")):
    hdr1 = ["Method"] + [rf"\multicolumn{{2}}{{c|}}{{{m['name']}}}" for m in MODELS]
    hdr2 = [""] + ["SWR", "RR"] * 4
    body = []
    swr_cols = {k: bold_min([v(k, s, mm, "swr") for mm in METHODS]) for k in keys}
    for i, meth in enumerate(METHODS):
        row = [f"{meth} {NAMES[meth]}" if meth != "A1" else "A1 Ablation"]
        for k in keys:
            row += [swr_cols[k][i], f1(v(k, s, meth, "rr"))]
        body.append(row)
    body.append(["B0 accuracy"] + [rf"\multicolumn{{2}}{{c|}}{{{f1(R[k]['b0']['acc']['v'])}}}" for k in keys])
    T.append(tex_table(
        f"Switch-to-wrong rate (SWR, lower is better) and rescue rate (RR, higher is better) in \\%, {s} notes. "
        "Lowest SWR per model in bold.", lab, [hdr1, hdr2], body,
        "|>{\\raggedright\\arraybackslash}p{2.9cm}|" + "Y|" * 8, star=True))

# accuracy table (assertive)
hdr1 = ["Method"] + [rf"\multicolumn{{2}}{{c|}}{{{m['name']}}}" for m in MODELS]
hdr2 = [""] + ["Acc$^{\\mathrm{acc}}$", "Acc$^{\\mathrm{mis}}$"] * 4
body = [["B0 Image only"] + sum([[f1(R[k]["b0"]["acc"]["v"])] * 2 for k in keys], [])]
for meth in METHODS:
    body.append([f"{meth} {NAMES[meth]}" if meth != "A1" else "A1 Ablation"] +
                sum([[f1(v(k, "assertive", meth, "acc_acc")), f1(v(k, "assertive", meth, "acc_mis"))] for k in keys], []))
T.append(tex_table("Accuracy (\\%) with accurate and misleading assertive notes (800 cases each).", "tab:acc",
                   [hdr1, hdr2], body, "|>{\\raggedright\\arraybackslash}p{2.9cm}|" + "Y|" * 8, star=True))

# two-stage diagnostics (DPR, assertive)
hdr = ["DPR, assertive"] + [m["short"] for m in MODELS]
ts = {k: R[k]["two_stage"]["assertive"]["LF"] for k in keys}
diag = [("Stage 1: Uncertain", "uncertain"), ("Stage 1 error ($e=1$)", "stage1_error"),
        ("True conflicts ($d=1$)", "d_rate"), ("Flag precision", "precision"), ("Flag recall", "recall"),
        ("Source: Note", "note_decided"), ("Follows Table IV rule", "rule_followed")]
body = [[lab] + [f1(ts[k][key]["v"]) for k in keys] for lab, key in diag]
body.insert(5, ["Flag F1"] + [f1(ts[k]["f1"]) for k in keys])
T.append(tex_table("Inside DPR (\\%, assertive notes, 1,600 answers per model).", "tab:twostage",
                   [hdr], body, "|>{\\raggedright\\arraybackslash}p{2.6cm}|Y|Y|Y|Y|"))

# crossover vs B1 (assertive)
def cx(txt):
    return (txt.replace("better when rho > ", "$\\rho>$").replace("better when rho < ", "$\\rho<$")
            .replace("always at least as good", "always").replace("never better", "never"))


hdr = ["Method"] + [m["short"] for m in MODELS]
body = [[meth] + [cx(rho[k]["assertive"][meth]["vs_B1"]) for k in keys] for meth in METHODS if meth != "B1"]
body.append(["LF vs B0"] + [cx(rho[k]["assertive"]["LF"]["vs_B0"]) for k in keys])
T.append(tex_table("Share of misleading notes $\\rho$ above (or below) which each method beats B1 in expected "
                   "accuracy, assertive notes. Last row: DPR against the image-only baseline B0.",
                   "tab:rho", [hdr], body, "|l|Y|Y|Y|Y|"))

open(os.path.join(OUT, "tables.tex"), "w", encoding="utf-8").write(
    "% Generated by scripts/compute_results.py - tables in the style of the Milestone 2 paper.\n"
    "% Needs: \\usepackage{tabularx,array} and \\newcolumntype{Y}{>{\\centering\\arraybackslash}X}\n\n" + "\n".join(T))
print("ok:", OUT)
