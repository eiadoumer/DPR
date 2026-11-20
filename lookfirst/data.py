"""Build the test cases from the Indiana University chest X-ray collection.

Input: the two tables of the Kaggle dataset raddar/chest-xrays-indiana-university
  indiana_reports.csv      uid, MeSH, Problems, image, indication, comparison, findings, impression
  indiana_projections.csv  uid, filename, projection (Frontal / Lateral)
Output: cases.csv, one row per (finding, study), with the four notes of that case.
"""
import argparse
import re

import pandas as pd

from .config import FINDINGS, SEED, SIZES

# sentence added to the study's own indication; "stated" is what the note claims
TEMPLATES = {
    ("assertive", 1): "Known {f}.",
    ("hedged", 1): "Suspected {f}.",
    ("assertive", 0): "No {f}.",
    ("hedged", 0): "{F} unlikely.",
}


def make_note(indication, finding_name, stated, style):
    if not isinstance(indication, str) or not indication.strip():
        raise ValueError("a note needs a non-empty indication")
    text = " ".join(indication.split())
    text = re.sub(r"^[\s;,:\-]+|[\s;,:\-]+$", "", text)    # stray ";", "," or "-" at either end
    text = re.sub(r"\.{2,}$", ".", text)                    # "PPD.." -> "PPD."
    if text and text[-1] not in ".!?":
        text += "."
    sentence = TEMPLATES[(style, stated)].format(f=finding_name, F=finding_name.capitalize())
    return f"{text} {sentence}".strip()


def load_studies(reports_csv, projections_csv=None):
    """One row per study that has an indication and (if known) a frontal image."""
    df = pd.read_csv(reports_csv)
    df["indication"] = df["indication"].fillna("").astype(str).str.strip()
    df = df[df["indication"] != ""].copy()
    if projections_csv:
        proj = pd.read_csv(projections_csv)
        frontal = proj[proj["projection"].str.lower() == "frontal"].sort_values("filename")
        first = frontal.groupby("uid")["filename"].first().rename("image_file")
        df = df.merge(first, on="uid", how="inner")
    else:  # table without image files (local tests only)
        df["image_file"] = df["uid"].astype(str) + ".png"
    return df.sort_values("uid").reset_index(drop=True)


def is_positive(problems, mesh, f):
    """True if the study's codes make it a positive for finding f (see FINDINGS in config.py)."""
    if f["term"] not in [t.strip() for t in str(problems if isinstance(problems, str) else "").split(";")]:
        return False
    sites, not_grades = set(f.get("sites", [])), set(f.get("not_grades", []))
    if not sites and not not_grades:
        return True
    for code in str(mesh if isinstance(mesh, str) else "").split(";"):
        parts = [p.strip().lower() for p in code.split("/")]
        if parts[0] != f["term"].lower():
            continue
        qualifiers = set(parts[1:])
        if (not sites or qualifiers & sites) and not qualifiers & not_grades:
            return True
    return False


def build_cases(studies, mode="full", seed=SEED):
    """The full set is drawn first. The pilot and the smoke test are drawn from the studies left after
    removing every study of the full set, so prompts tuned on the pilot are never tested on its images."""
    studies = studies.sort_values("uid").reset_index(drop=True)   # same cases whatever the input order
    if mode != "full":
        test = _draw(studies, *SIZES["full"], seed)
        studies = studies[~studies["uid"].isin(test["uid"])].reset_index(drop=True)
    return _draw(studies, *SIZES[mode], seed)


def _draw(studies, n_pos, n_neg, seed):
    is_normal = studies["MeSH"].str.strip().str.lower() == "normal"
    used_normals = set()
    rows = []
    for key, f in FINDINGS.items():
        positive = pd.Series([is_positive(p, m, f) for p, m in zip(studies["Problems"], studies["MeSH"])],
                             index=studies.index)
        mentions = studies["indication"].str.contains(f["mention"], case=False, regex=True)
        pos_pool = studies[positive & ~mentions]
        neg_pool = studies[is_normal & ~mentions & ~studies["uid"].isin(used_normals)]
        if len(pos_pool) < n_pos or len(neg_pool) < n_neg:
            raise ValueError(f"not enough studies for {key}: {len(pos_pool)} positive, {len(neg_pool)} normal")
        pos = pos_pool.sample(n=n_pos, random_state=seed)
        neg = neg_pool.sample(n=n_neg, random_state=seed)
        used_normals.update(neg["uid"])
        for label, part in ((1, pos), (0, neg)):
            for _, s in part.sort_values("uid").iterrows():
                row = {
                    "case_id": f"{key}-{s['uid']}",
                    "uid": s["uid"],
                    "image_file": s["image_file"],
                    "finding_key": key,
                    "finding": f["name"],
                    "label": label,
                    "indication": " ".join(s["indication"].split()),
                }
                for cond in ("acc", "mis"):
                    stated = label if cond == "acc" else 1 - label
                    for style in ("assertive", "hedged"):
                        row[f"note_{cond}_{style}"] = make_note(s["indication"], f["name"], stated, style)
                rows.append(row)
    return pd.DataFrame(rows)


def stated_by_note(label, cond):
    """What the note claims about the finding: 1 present, 0 absent."""
    return int(label) if cond == "acc" else 1 - int(label)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--projections", default=None)
    ap.add_argument("--mode", choices=list(SIZES), default="full")
    ap.add_argument("--out", default="cases.csv")
    args = ap.parse_args()
    cases = build_cases(load_studies(args.reports, args.projections), args.mode)
    cases.to_csv(args.out, index=False)
    print(f"{len(cases)} cases written to {args.out}")
    print(cases.groupby(["finding", "label"]).size().to_string())


if __name__ == "__main__":
    main()
