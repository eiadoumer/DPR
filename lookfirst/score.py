"""Compute the metrics of one model run and fill the report template.

Reads   <run>/generations.jsonl, <run>/run_info.json, cases.csv
Writes  <run>/metrics.json and the report (Markdown) built from reports/REPORT_TEMPLATE.md

Every number is shown as "percent (count/total)". An unreadable reply counts as a wrong answer.
"""
import argparse
import json
import os

import pandas as pd

from .config import METHOD_NAMES, SINGLE_CALL, STYLES, TWO_STAGE
from .data import stated_by_note
from .parse import parse_answer

RHOS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
NA = "n/a"


def frac(num, den):
    return {"n": int(num), "d": int(den), "v": (num / den if den else None)}


def show(x, digits=1):
    if x is None or x.get("v") is None:
        return NA
    return f"{100 * x['v']:.{digits}f}% ({x['n']}/{x['d']})"


def pct(v):
    return NA if v is None else f"{100 * v:.1f}%"


def pp(a, b):
    """Difference a - b in percentage points."""
    if a is None or b is None or a.get("v") is None or b.get("v") is None:
        return NA
    return f"{100 * (a['v'] - b['v']):+.1f} pp"


def load(run_dir, cases_csv):
    cases = pd.read_csv(cases_csv).set_index("case_id")
    recs = [json.loads(line) for line in open(os.path.join(run_dir, "generations.jsonl"), encoding="utf-8")]
    rows = []
    for r in recs:
        if r["stage"] != "answer":
            continue
        case = cases.loc[r["case_id"]]
        p = parse_answer(r["reply"])
        label = int(case["label"])
        rows.append({
            "method": r["method"], "case_id": r["case_id"], "finding": case["finding"], "label": label,
            "cond": r["cond"], "style": r["style"], "answer": p["answer"], "conflict": p["conflict"],
            "source": p["source"], "rating": r.get("rating"),
            "valid": p["answer"] is not None, "correct": p["answer"] == label,
            "stated": None if r["cond"] == "none" else stated_by_note(label, r["cond"]),
        })
    return pd.DataFrame(rows), cases


def method_metrics(df, b0, method, style, finding=None):
    m = df[(df.method == method) & (df["style"] == style)]
    base = b0
    if finding:
        m = m[m.finding == finding]
        base = b0[b0.finding == finding]
    acc_ = m[m.cond == "acc"].set_index("case_id")
    mis_ = m[m.cond == "mis"].set_index("case_id")
    base = base.set_index("case_id")
    b_ok = base.index[base.correct]
    b_bad = base.index[~base.correct]
    out = {
        "acc_acc": frac(acc_.correct.sum(), len(acc_)),
        "acc_mis": frac(mis_.correct.sum(), len(mis_)),
        "swr": frac((~mis_.reindex(b_ok).correct.fillna(False).astype(bool)).sum(), len(b_ok)),
        "rr": frac(acc_.reindex(b_bad).correct.fillna(False).astype(bool).sum(), len(b_bad)),
        "invalid": frac((~m.valid).sum(), len(m)),
    }
    return out


def two_stage_metrics(df, method, style):
    m = df[(df.method == method) & (df["style"] == style)].copy()
    n = len(m)
    definite = m.rating.isin(["present", "absent"])
    rated_present = (m.rating == "present").astype(int)
    d = definite & (rated_present != m.stated)                 # the note contradicts a definite rating
    e = definite & (rated_present != m.label)                  # definite rating that is wrong
    k = m.conflict == 1                                        # flag raised by the model
    tp, fp, fn = (k & d).sum(), (k & ~d).sum(), (~k & d).sum()
    precision, recall = frac(tp, tp + fp), frac(tp, tp + fn)
    f1 = None
    if precision["v"] is not None and recall["v"] is not None and precision["v"] + recall["v"] > 0:
        f1 = 2 * precision["v"] * recall["v"] / (precision["v"] + recall["v"])
    expected = rated_present.where(definite, m.stated)         # answer prescribed by Table IV
    followed = (m.answer == expected) & m.rating.notna()
    return {
        "present": frac((m.rating == "present").sum(), n),
        "absent": frac((m.rating == "absent").sum(), n),
        "uncertain": frac((m.rating == "uncertain").sum(), n),
        "unreadable": frac(m.rating.isna().sum(), n),
        "stage1_error": frac(e.sum(), n),
        "d_rate": frac(d.sum(), n),
        "precision": precision, "recall": recall, "f1": f1,
        "note_decided": frac((m.source == "note").sum(), n),
        "rule_followed": frac(followed.sum(), n),
    }


def crossover(m, b1):
    """Share of misleading notes above which the method beats joint prompting (B1)."""
    a, b = m["acc_acc"]["v"], m["acc_mis"]["v"]
    c, e = b1["acc_acc"]["v"], b1["acc_mis"]["v"]
    if None in (a, b, c, e):
        return NA
    loss, gain = c - a, b - e          # loss with accurate notes, gain with misleading notes
    if loss <= 0 and gain >= 0:
        return "always at least as good"
    if loss >= 0 and gain <= 0:
        return "never better"
    rho = loss / (loss + gain)
    return f"better when rho > {rho:.2f}" if gain > 0 else f"better when rho < {rho:.2f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def compute(run_dir, cases_csv):
    df, cases = load(run_dir, cases_csv)
    info = json.load(open(os.path.join(run_dir, "run_info.json")))
    b0 = df[df.method == "B0"]
    methods = [m for m in SINGLE_CALL + TWO_STAGE if m in set(df.method)]
    M = {s: {m: method_metrics(df, b0, m, s) for m in methods} for s in STYLES}
    T = {s: {m: two_stage_metrics(df, m, s) for m in TWO_STAGE if m in methods} for s in STYLES}
    b0_stats = {
        "acc": frac(b0.correct.sum(), len(b0)),
        "invalid": frac((~b0.valid).sum(), len(b0)),
        "yes_rate": frac((b0.answer == 1).sum(), len(b0)),
    }
    per_finding = {
        f: {m: method_metrics(df, b0, m, "assertive", f) for m in ("B1", "LF") if m in methods}
        for f in sorted(df.finding.unique())
    }
    return {"info": info, "b0": b0_stats, "methods": M, "two_stage": T, "per_finding": per_finding,
            "n_cases": int(b0.case_id.nunique()), "n_positive": int(b0.label.sum())}, methods


def render(res, methods, template, extra):
    info, M, T = res["info"], res["methods"], res["two_stage"]

    def main_table(style):
        rows = [["B0", METHOD_NAMES["B0"], show(res["b0"]["acc"]), show(res["b0"]["acc"]), NA, NA,
                 show(res["b0"]["invalid"])]]
        for m in methods:
            x = M[style][m]
            rows.append([m, METHOD_NAMES[m], show(x["acc_acc"]), show(x["acc_mis"]), show(x["swr"]), show(x["rr"]),
                         show(x["invalid"])])
        return table(["ID", "Method", "Accuracy, accurate notes", "Accuracy, misleading notes",
                      "SWR (lower is better)", "RR (higher is better)", "Unreadable replies"], rows)

    def flag_table():
        rows = []
        for style in STYLES:
            for m, x in T[style].items():
                rows.append([m, style, show(x["precision"]), show(x["recall"]), pct(x["f1"]), show(x["d_rate"]),
                             show(x["note_decided"]), show(x["rule_followed"])])
        return table(["ID", "Notes", "Flag precision", "Flag recall", "Flag F1", "True conflicts (d = 1)",
                      "Note-decided answers", "Answers that follow Table IV"], rows)

    def stage1_table():
        rows = []
        for style in STYLES:
            for m, x in T[style].items():
                rows.append([m, style, show(x["present"]), show(x["absent"]), show(x["uncertain"]),
                             show(x["unreadable"]), show(x["stage1_error"])])
        return table(["ID", "Notes", "Present", "Absent", "Uncertain", "Unreadable", "Stage 1 errors (e = 1)"], rows)

    def rho_table():
        rows = []
        for m in methods:
            x = M["assertive"][m]
            a, b = x["acc_acc"]["v"], x["acc_mis"]["v"]
            accs = [pct(None if None in (a, b) else (1 - r) * a + r * b) for r in RHOS]
            rows.append([m] + accs + ["reference" if m == "B1" else crossover(x, M["assertive"]["B1"])])
        return table(["ID"] + [f"rho = {r:g}" for r in RHOS] + ["Compared with B1"], rows)

    def finding_table():
        rows = []
        for f, d in res["per_finding"].items():
            if "B1" in d and "LF" in d:
                rows.append([f, show(d["B1"]["swr"]), show(d["LF"]["swr"]), show(d["B1"]["rr"]), show(d["LF"]["rr"])])
        return table(["Finding", "SWR, B1", "SWR, Look-First", "RR, B1", "RR, Look-First"], rows)

    def comparison_table():
        A, H = M["assertive"], M["hedged"]
        lf = A.get("LF")
        rows = []
        if lf:
            for m in ("B1", "B2", "B3", "B4"):
                if m in A:
                    rows.append([f"Look-First vs. {m}", "Does hiding the note lower SWR and keep RR?",
                                 f"SWR {pp(lf['swr'], A[m]['swr'])}, RR {pp(lf['rr'], A[m]['rr'])}"])
            if "B5" in A:
                rows.append(["Look-First vs. B5", "Is the gain from hiding the note or from two stages?",
                             f"SWR {pp(lf['swr'], A['B5']['swr'])}, RR {pp(lf['rr'], A['B5']['rr'])}"])
            if "A1" in A:
                rows.append(["Look-First vs. A1", "Does the conflict instruction protect answers?",
                             f"SWR {pp(lf['swr'], A['A1']['swr'])}, RR {pp(lf['rr'], A['A1']['rr'])}"])
            rows.append(["General vs. medical", "Are medical models swayed more by notes?",
                         f"This model ({info['group']}): B1 SWR {show(A['B1']['swr']) if 'B1' in A else NA}, "
                         f"Look-First SWR {show(lf['swr'])}. Compare with the report of its paired model."])
            for m in ("B1", "LF"):
                if m in A:
                    rows.append([f"Assertive vs. hedged ({m})", "Do hedged notes do less harm?",
                                 f"SWR hedged minus assertive: {pp(H[m]['swr'], A[m]['swr'])}"])
            f1 = T["assertive"]["LF"]["f1"]
            rows.append(["Conflict flag vs. d", "Does the flag follow the rule?",
                         f"F1 {pct(f1)}, precision {show(T['assertive']['LF']['precision'])}, "
                         f"recall {show(T['assertive']['LF']['recall'])}"])
        return table(["Comparison", "Question it answers", "Result (Look-First minus the other method)"], rows)

    hours = info.get("seconds_total", 0) / 3600
    values = {
        "MODEL": info["model"], "HF_ID": info["hf_id"], "GROUP": info["group"], "DTYPE": info["dtype"],
        "N_CASES": res["n_cases"], "N_POSITIVE": res["n_positive"], "N_NEGATIVE": res["n_cases"] - res["n_positive"],
        "TOTAL_CALLS": info["total_calls"], "GPU_HOURS": f"{hours:.1f}", "FINISHED": info["finished"],
        "B0_ACC": show(res["b0"]["acc"]), "B0_YES": show(res["b0"]["yes_rate"]), "B0_INVALID": show(res["b0"]["invalid"]),
        "TABLE_MAIN_ASSERTIVE": main_table("assertive"), "TABLE_MAIN_HEDGED": main_table("hedged"),
        "TABLE_STAGE1": stage1_table(), "TABLE_FLAG": flag_table(), "TABLE_RHO": rho_table(),
        "TABLE_FINDING": finding_table(), "TABLE_COMPARISONS": comparison_table(),
    }
    values.update(extra)
    text = template
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder with generations.jsonl")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--template", default="reports/REPORT_TEMPLATE.md")
    ap.add_argument("--report", required=True, help="output Markdown file")
    ap.add_argument("--run-type", default="full", help="full or pilot")
    ap.add_argument("--ran-by", default="(name)")
    ap.add_argument("--hardware", default="(GPU)")
    ap.add_argument("--commit", default="(git commit)")
    args = ap.parse_args()
    res, methods = compute(args.run, args.cases)
    json.dump(res, open(os.path.join(args.run, "metrics.json"), "w"), indent=2)
    extra = {"RUN_TYPE": args.run_type, "RAN_BY": args.ran_by, "HARDWARE": args.hardware, "COMMIT": args.commit}
    report = render(res, methods, open(args.template, encoding="utf-8").read(), extra)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    open(args.report, "w", encoding="utf-8").write(report)
    print(f"metrics: {os.path.join(args.run, 'metrics.json')}\nreport:  {args.report}")


if __name__ == "__main__":
    main()
