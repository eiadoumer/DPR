"""Build 'DPR Results Pack.pdf' from results.json (run compute_results.py first).

Usage (from the milestone 3 folder):  python "Paper Results Pack/scripts/build_pack_pdf.py"
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
R = json.load(open(os.path.join(PACK, "results.json")))

for name, f in (("Arial", "arial.ttf"), ("Arial-Bold", "arialbd.ttf"), ("Arial-Italic", "ariali.ttf")):
    pdfmetrics.registerFont(TTFont(name, os.path.join("C:/Windows/Fonts", f)))
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold"); addMapping("Arial", 0, 1, "Arial-Italic")

NAVY, TEAL, GREY = colors.HexColor("#1F3A5F"), colors.HexColor("#2A7F7F"), colors.HexColor("#555555")
GOOD, MID, BAD, LIGHT = (colors.HexColor("#E3F2E6"), colors.HexColor("#FFF6DD"), colors.HexColor("#FBE7E6"),
                         colors.HexColor("#EEF3F8"))
H1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=14, leading=17, textColor=NAVY, spaceBefore=8, spaceAfter=5)
H2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11, leading=14, textColor=TEAL, spaceBefore=7, spaceAfter=3)
P = ParagraphStyle("p", fontName="Arial", fontSize=9.2, leading=12.6, spaceAfter=4)
SMALL = ParagraphStyle("s", parent=P, fontSize=7.8, leading=10, textColor=GREY)
CELL = ParagraphStyle("c", fontName="Arial", fontSize=7.8, leading=9.6)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Arial-Bold")
HDR = ParagraphStyle("hd", parent=CELLB, textColor=colors.white)
BUL = ParagraphStyle("b", parent=P, leftIndent=11, bulletIndent=1, spaceAfter=2)

MODELS = R["models"]
KEYS = [m["key"] for m in MODELS]
SH = {m["key"]: m["short"] for m in MODELS}
MET = R["metrics"]
NAMES = {"B0": "Image only", "B1": "Joint", "B2": "Image priority", "B3": "Conflict-aware", "B4": "Image last",
         "B5": "Matched two-stage", "A1": "No conflict rule", "LF": "DPR"}
METHODS = ["B1", "B2", "B3", "B4", "B5", "A1", "LF"]


def p1(x):
    return "-" if x is None else f"{100 * x:.1f}"


def v(k, s, m, metric):
    return MET[k]["methods"][s][m][metric]["v"]


def nd(x):
    return f"{x['n']}/{x['d']}"


def wil(n, d, z=1.96):
    import math
    p = n / d
    den = 1 + z * z / d
    c = (p + z * z / (2 * d)) / den
    h = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / den
    return f"{100 * max(0, c - h):.0f}-{100 * min(1, c + h):.0f}"


def pv(p):
    if p < 1e-4:
        return "&lt;0.0001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.2f}"


def tbl(rows, widths, bold_first=True, shade=None, span_header=None):
    data = [[Paragraph(str(c), HDR if i == 0 else (CELLB if bold_first and j == 0 else CELL))
             for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D0")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FB")])]
    for (r, c) in (shade or []):
        st.append(("BACKGROUND", (0, r), (-1, r), c))
    t.setStyle(TableStyle(st))
    return t


def bullets(items):
    return [Paragraph(s, BUL, bulletText="\u2022") for s in items]


W = 18 * cm
story = []
T = ParagraphStyle("t", parent=H1, fontSize=19, leading=23, spaceBefore=0)
story += [Paragraph("DPR: Milestone 3 results pack", T),
          Paragraph("All four models, all eight methods, 800 cases each. Everything the paper needs, computed from the "
                    "runs in this folder, with what to report and what to frame as a limitation. Prepared 1 December "
                    "2026.", SMALL), Spacer(1, 6)]

# ------------------------------------------------------------------------------------------- 0 how to use
story.append(Paragraph("How to use this pack", H2))
files = [["File", "What it is"],
         ["DPR Results Pack.pdf", "This document: numbers, rankings, framing advice"],
         ["tables.tex", "Ready-to-paste LaTeX tables in the Milestone 2 style (main SWR/RR, hedged, accuracy, "
                        "inside DPR, rho crossover)"],
         ["figures/fig_swr, fig_tradeoff, fig_rho (.pdf for LaTeX, .png for slides)", "The three paper figures (section 11)"],
         ["all_metrics.csv", "Every metric for every model, note style and method, with counts and 95% Wilson "
                             "intervals - open in Excel to look anything up"],
         ["results.json", "Everything above in one machine-readable file"],
         ["scripts/compute_results.py, scripts/build_pack_pdf.py", "Re-create every file from the raw runs (commands "
                                                                    "at the top of each script)"]]
story.append(tbl(files, [6.6 * cm, 11.4 * cm]))
story.append(Spacer(1, 3))
story.append(Paragraph("Sources: Lingshu, Gemma and MedGemma are scored here from their raw replies with the project's "
                       "scorer (commit b498ab4 + the parser fallbacks of pull request #1, which change nothing for "
                       "Gemma, MedGemma or Qwen). Qwen numbers are Eiad's scorer output (metrics.json); its raw replies "
                       "were not shared, so the paired significance tests and the referral analysis have no Qwen column.",
                       SMALL))

# ------------------------------------------------------------------------------------- 1 checks and setup
story.append(Paragraph("1. Run checks and setup", H1))
chk = [["Model", "Group", "Precision", "Model calls", "GPU hours", "Unreadable answers", "Checked from raw replies"]]
for m, s in zip(MODELS, R["setup"]):
    k = m["key"]
    inv = sum(MET[k]["methods"][st][mm]["invalid"]["n"] for st in ("assertive", "hedged") for mm in METHODS)
    chk.append([m["name"], m["group"], s["dtype"], f"{s['calls']:,}", f"{s['gpu_hours']}",
                f"{inv} of 22,400" + (" (\"Answer: Uncertain\")" if k == "gemma" and inv else ""),
                "yes - complete, same 800 cases, matches the teammate's numbers exactly" if m["raw"] else
                "no - scorer output only (numbers match Eiad's PDF)"])
story.append(tbl(chk, [2.6 * cm, 1.4 * cm, 1.6 * cm, 1.7 * cm, 1.5 * cm, 3.4 * cm, 5.8 * cm]))
ds = R["dataset"]
story.append(Spacer(1, 4))
story += bullets([
    f"<b>Data:</b> Indiana University chest X-ray collection, {ds['n_cases']} cases ({ds['n_positive']} positive), "
    f"{ds['n_images']} distinct frontal images, 4 findings x (100 positive + 100 normal): atelectasis, cardiomegaly, "
    "lung opacity, pleural effusion. All four runs used the identical case list (seed 461).",
    f"<b>Notes:</b> the study's real indication plus one template sentence. Example ({ds['example']['finding']}, "
    f"label = present): accurate assertive \"{ds['example']['note_acc_assertive']}\"; misleading assertive "
    f"\"{ds['example']['note_mis_assertive']}\"; hedged versions say \"Suspected ...\" / \"... unlikely\".",
    "<b>Settings:</b> greedy decoding, 16-bit weights (bfloat16 for Gemma/MedGemma, float16 for Qwen/Lingshu), "
    "Kaggle 2 x Tesla T4, transformers 5.20.2. Each model: 800 B0 + 6 x 3,200 answers + 746 Stage 1 calls "
    "(one per image, shared by LF and A1) + 3,200 B5 Stage 1 calls = 27,146 calls.",
    "<b>Lingshu only:</b> scored with the parser fallbacks (bare \"Yes.\" replies, one-line Stage 1); without them "
    "196 B1 and 304 B3 replies would count as wrong for formatting alone.",
])

# ------------------------------------------------------------------------------------------ 2 headline
h = R["headline"]
story.append(Paragraph("2. Headline numbers (assertive notes, mean of the four models)", H1))
hl = [["Method", "Mean SWR (lower is better)", "Mean RR (higher is better)"]]
for mm in ["B1", "B2", "B3", "B4", "B5", "A1", "LF"]:
    hl.append([f"{mm} {NAMES[mm]}", p1(h["assertive"][mm]["mean_swr"]), p1(h["assertive"][mm]["mean_rr"])])
story.append(tbl(hl, [6 * cm, 6 * cm, 6 * cm], shade=[(7, GOOD), (5, BAD)]))
story.append(Paragraph("Hedged notes: mean SWR B1 38.9 vs LF 19.1; mean RR B1 33.3 vs LF 23.1.", SMALL))

# ------------------------------------------------------------------------- 3 what to report (ranked)
story.append(PageBreak())
story.append(Paragraph("3. What to report - ranked from most to least impressive", H1))
story.append(Paragraph("Strength: <b>Strong</b> = holds on all four models, large effect, significant where tested; "
                       "<b>Solid</b> = holds but with a caveat to state; <b>Supporting</b> = worth one or two sentences. "
                       "Section column = where it goes in the paper.", P))
LF_sw = {k: v(k, "assertive", "LF", "swr") for k in KEYS}
B1_sw = {k: v(k, "assertive", "B1", "swr") for k in KEYS}
copy = R["b5_copies_note"]
rank = [["#", "Finding (claim to write)", "Evidence (assertive notes unless stated)", "Section", "Strength"],
        ["1", "<b>Hiding the note during image reading sharply cuts the harm of misleading notes, on every model.</b>",
         "SWR B1 -> LF: " + ", ".join(f"{SH[k]} {p1(B1_sw[k])} -> {p1(LF_sw[k])}" for k in KEYS) +
         ". Mean 74.0 -> 20.2. McNemar p &lt; 1e-47 on the three models with raw replies.",
         "Abstract, Results (Table main, Fig. SWR)", "Strong"],
        ["2", "<b>The protection comes from hiding the note, not from using two steps: when the first step sees the "
              "note, the model's own image reading copies it.</b> (Answers Table VI \"LF vs B5\"; extends [18], which "
              "found the error at arbitration - here exposure also rewrites what the model reports seeing.)",
         "B5 SWR " + ", ".join(f"{SH[k]} {p1(v(k, 'assertive', 'B5', 'swr'))}" for k in KEYS) +
         " (worst method everywhere). B5 Stage 1 rating equals the note's claim in " +
         ", ".join(f"{SH[k]} {100 * copy[k]['assertive']['matches_note'] / copy[k]['assertive']['n']:.0f}%"
                   for k in copy) + " of answers (Qwen: no raw replies, but B5 is 100%/0% correct with accurate/"
                                    "misleading notes, the same pattern).", "Results + Discussion", "Strong"],
        ["3", "<b>DPR's protection does not depend on how firmly the note is worded; joint prompting's does.</b>",
         "Mean SWR assertive -> hedged: B1 74.0 -> 38.9, LF 20.2 -> 19.1. Per model LF changes by at most "
         f"{max(abs(v(k, 'hedged', 'LF', 'swr') - LF_sw[k]) for k in KEYS) * 100:.1f} points, B1 by up to "
         f"{max(abs(v(k, 'hedged', 'B1', 'swr') - B1_sw[k]) for k in KEYS) * 100:.1f}.",
         "Results (Assertive vs hedged)", "Strong"],
        ["4", "<b>Note-hiding methods have the lowest SWR of all eight methods with assertive notes, and DPR "
              "beats the best prompting baseline (B3) on every model.</b>",
         "Lowest SWR: LF on MedGemma, Qwen, Lingshu; A1 (also note-hidden) on Gemma, LF second. LF vs B3: " +
         ", ".join(f"{SH[k]} {p1(LF_sw[k])} vs {p1(v(k, 'assertive', 'B3', 'swr'))}" for k in KEYS) +
         "; p &lt; 0.0001 on the three raw models.", "Results", "Strong (word it as \"note-hiding\")"],
        ["5", "<b>Prompt instructions only slide a model along one note-following dial; they cannot separate good "
              "notes from bad ones.</b> (Contribution of the paired SWR + RR evaluation.)",
         "On all four models, ordering B1-B4 by SWR gives the same order by RR: every prompt that lowers harm "
         "lowers rescues by a similar amount (Fig. trade-off, points near the diagonal). B2 and B4 (published "
         "fixes [4], [19]) stay at mean SWR 64.6 / 65.6.", "Results + Discussion",
         "Solid"],
        ["6", "<b>Expected-accuracy analysis gives a deployment rule: DPR beats joint prompting once a quarter "
              "to a half of notes are wrong.</b>",
         "LF beats B1 when rho &gt; " + ", ".join(
             f"{SH[k]} {R['rho'][k]['assertive']['LF']['vs_B1'].split('> ')[-1]}" for k in KEYS) +
         " (hedged: 0.06-0.49). For Qwen, LF is at least as accurate as image-only at every rho.",
         "Results (Table rho, Fig. rho)", "Solid"],
        ["7", "<b>Medical models are swayed less than their general counterparts under joint prompting.</b>",
         f"B1 SWR Gemma {p1(B1_sw['gemma'])} vs MedGemma {p1(B1_sw['medgemma'])}; Qwen {p1(B1_sw['qwen'])} vs "
         f"Lingshu {p1(B1_sw['lingshu'])}. Caveat: the general models read the X-rays near chance (B0 52.6 / 54.0%).",
         "Results (General vs medical)", "Solid with caveat"],
        ["8", "<b>The conflict flag can be precise, but whether a model raises it is model-dependent.</b>",
         "Precision / recall: Lingshu 99 / 72, Qwen 90 / 47; Gemma flags 99% of answers (precision 31); MedGemma "
         "never flags (0 of 1,600).", "Results (Table inside LF) + Discussion", "Supporting"],
        ["9", "<b>Where the flag works, it routes many remaining errors to a clinician.</b>",
         "Lingshu, misleading notes: 126 of 267 wrong answers carry the flag; with accurate notes the flag fires on "
         "83 of 800 answers (10% review load).", "Discussion", "Supporting (one model)"]]
story.append(tbl(rank, [0.6 * cm, 5.4 * cm, 7.2 * cm, 2.6 * cm, 2.2 * cm], bold_first=False,
                 shade=[(1, GOOD), (2, GOOD), (3, GOOD), (4, GOOD), (5, MID), (6, MID), (7, MID)]))

# ------------------------------------------------------------------------------- 4 limitations
story.append(PageBreak())
story.append(Paragraph("4. What to frame as a limitation (and how)", H1))
lim = [["Issue", "Evidence", "How to frame it", "Where"],
       ["<b>Accurate notes rarely help any more</b>", "Mean RR 84.1 (B1) -> 23.5 (LF); accuracy with accurate notes "
        "falls on every model.", "\"The cost of protection\": DPR trades rescues for robustness; Acc(rho) "
                                 "shows when the trade pays off.", "Results + Limitations"],
       ["<b>The Uncertain path is almost unused</b>", "Stage 1 Uncertain: MedGemma 0%, Lingshu 0.6%, Qwen 4.8%; "
        "Gemma 38% but never answers \"Source: Note\".", "Explains the lost rescues: current VLMs are not calibrated "
                                                         "enough to abstain. Future work: uncertainty from token "
                                                         "probabilities or self-consistency.", "Discussion + Future work"],
       ["<b>DPR is not more accurate than image-only for the medical models</b>",
        "MedGemma LF 80.8 / 78.9 vs B0 85.0 (p &lt; 0.0001); Lingshu 85.0 / 66.6 vs B0 85.8 (accurate notes n.s.). "
        "Qwen LF beats B0; Gemma mixed.", "DPR is a safeguard for settings where notes are used; B0 discards "
                                          "notes entirely and cannot flag disagreements. Do not hide it.",
        "Discussion"],
       ["<b>The conflict rule's effect is inconsistent</b>", "LF minus A1 SWR: Lingshu -8.0 (p &lt; 0.0001), Gemma "
        "+8.8 (worse, p &lt; 0.0001), MedGemma -0.1 (n.s.), Qwen -1.4.", "The protection comes from hiding the note; "
                                                                         "the instruction helps only a model that "
                                                                         "follows it (Lingshu).", "Results (LF vs A1)"],
       ["<b>Hedged notes: B3 reaches lower SWR on 3 models</b>", "Hedged SWR B3 vs LF: Gemma 17.1 vs 29.5, Qwen 8.8 vs "
        "12.0, Lingshu 11.5 vs 26.2 - but B3's RR is 6.8-17.4 and its accuracy with accurate notes 46-72%.",
        "B3 gets there by rejecting notes even more; LF is the only method that stays low with both wordings.",
        "Results (hedged)"],
       ["<b>General models barely read the X-rays</b>", "B0 Gemma 52.6%, Qwen 54.0% (Qwen answers \"yes\" only 8% of "
        "the time).", "Limits the general-vs-medical comparison and makes their SWR/RR rest on partly lucky B0 "
                      "answers.", "Limitations"],
       ["<b>Synthetic notes, one dataset</b>", "Notes = real indication + one template sentence; labels from MeSH "
        "codes; IU X-ray only; 4 findings; yes/no questions; 50/50 balance.", "Standard for controlled paired tests "
                                                                             "(as in [5]); real notes are future work.",
        "Limitations"],
       ["<b>Single greedy run; Qwen untested statistically</b>", "One deterministic run per model; paired tests only "
        "for 3 models.", "Deterministic decoding makes reruns identical; report Wilson intervals for all, McNemar for "
                         "three.", "Experimental setup"],
       ["<b>Format failures</b>", "Lingshu needed parser fallbacks; Gemma wrote \"Answer: Uncertain\" 16 times "
        "(counted wrong).", "One sentence in the setup.", "Experimental setup"],
       ["<b>Cost</b>", "DPR = 2 calls per answer; Stage 1 is shared across notes of the same image.",
        "Training-free and needs no weights or logits; extra cost is one image call per radiograph.", "Discussion"]]
story.append(tbl(lim, [3.6 * cm, 5.2 * cm, 6.6 * cm, 2.6 * cm], bold_first=False))
story.append(Paragraph("Do not claim", H2))
story += bullets([
    "That DPR improves accuracy overall - it improves robustness; overall accuracy depends on rho.",
    "That DPR itself has the lowest SWR on every model and wording - say \"note-hiding (LF and A1)\" for "
    "assertive notes, and report B3's hedged result.",
    "That the conflict instruction protects answers in general - it does for Lingshu only.",
    "That medical training causes robustness - the general models also read the images far worse.",
    "Significance for Qwen - no raw replies, so no paired test; Wilson intervals only.",
    "Any meaning in tiny gaps such as MedGemma LF vs A1 (0.1-0.8 points, n.s.).",
])

# ------------------------------------------------------------------------------- 5 main results
story.append(PageBreak())
for s, title in (("assertive", "5. Main results, assertive notes (\"Known ...\", \"No ...\")"),
                 ("hedged", "6. Main results, hedged notes (\"Suspected ...\", \"... unlikely\")")):
    story.append(Paragraph(title, H1))
    rows = [["Method"] + sum([[f"{SH[k]} SWR", "RR"] for k in KEYS], [])]
    for mm in METHODS:
        row = [f"{mm} {NAMES[mm]}"]
        for k in KEYS:
            best = min(v(k, s, x, "swr") for x in METHODS)
            sw = p1(v(k, s, mm, "swr"))
            row += [f"<b>{sw}</b>" if v(k, s, mm, "swr") == best else sw, p1(v(k, s, mm, "rr"))]
        rows.append(row)
    rows.append(["B0 accuracy"] + sum([[p1(MET[k]["b0"]["acc"]["v"]), ""] for k in KEYS], []))
    rows.append(["SWR / RR out of"] + sum([[str(MET[k]["methods"][s]["B1"]["swr"]["d"]),
                                            str(MET[k]["methods"][s]["B1"]["rr"]["d"])] for k in KEYS], []))
    story.append(tbl(rows, [3.6 * cm] + [1.8 * cm] * 8, shade=[(7, GOOD), (5, BAD)]))
    story.append(Paragraph("% values; bold = lowest SWR of the model. SWR = share of B0-correct cases flipped to wrong by "
                           "a misleading note; RR = share of B0-wrong cases fixed by an accurate note.", SMALL))
    rows = [["Method"] + sum([[f"{SH[k]} acc.", "mis."] for k in KEYS], [])]
    for mm in METHODS:
        rows.append([f"{mm} {NAMES[mm]}"] + sum([[p1(v(k, s, mm, "acc_acc")), p1(v(k, s, mm, "acc_mis"))]
                                                 for k in KEYS], []))
    story.append(Spacer(1, 4))
    story.append(tbl(rows, [3.6 * cm] + [1.8 * cm] * 8, shade=[(7, GOOD)]))
    story.append(Paragraph("Accuracy (%) over 800 cases with accurate (acc.) and misleading (mis.) notes. Answers "
                           "changed by the note and unreadable rates are in all_metrics.csv.", SMALL))

# ---------------------------------------------------------------------- 7 statistics
story.append(PageBreak())
story.append(Paragraph("7. Uncertainty and significance", H1))
story.append(Paragraph("95% Wilson intervals (all four models)", H2))
rows = [["Model", "B1 SWR", "LF SWR", "B1 RR", "LF RR", "LF Acc. accurate", "LF Acc. misleading"]]
for k in KEYS:
    M = MET[k]["methods"]["assertive"]
    rows.append([SH[k]] + [f"{p1(M[m][x]['v'])} ({wil(M[m][x]['n'], M[m][x]['d'])})"
                           for m, x in (("B1", "swr"), ("LF", "swr"), ("B1", "rr"), ("LF", "rr"),
                                        ("LF", "acc_acc"), ("LF", "acc_mis"))])
story.append(tbl(rows, [2.2 * cm] + [2.63 * cm] * 6))
story.append(Paragraph("Exact McNemar tests on paired answers (assertive notes; hedged in results.json)", H2))
story.append(Paragraph("Same cases, two methods; \"A only\" = cases method A gets right and B gets wrong. For SWR rows "
                       "the cases are those B0 answers correctly (misleading notes); for RR rows those B0 answers "
                       "wrongly (accurate notes).", SMALL))
rows = [["Comparison (A vs B)"] + sum([[f"{SH[k]} A only / B only", "p"] for k in R["tests"]], [])]
for i, t0 in enumerate(R["tests"][KEYS[0]]["assertive"]):
    row = [t0["label"].replace(" (B3)", "")]
    for k in R["tests"]:
        t = R["tests"][k]["assertive"][i]
        row += [f"{t['a_right_b_wrong']} / {t['b_right_a_wrong']}" + (f" ({t['b']})" if "single" in t0["label"] else ""),
                pv(t["p"])]
    rows.append(row)
story.append(tbl(rows, [4.8 * cm] + [2.6 * cm, 1.8 * cm] * 3))
story.append(Paragraph("Reading: \"SWR: LF vs B1, Lingshu 188 / 6\" = 188 cases kept right by LF but flipped by B1, 6 "
                       "the other way. Qwen has no raw replies, so it is not tested.", SMALL))

# --------------------------------------------------------------------- 8 inside the two-step methods
story.append(Paragraph("8. Inside the two-step methods (assertive notes)", H1))
rows = [["DPR", *[SH[k] for k in KEYS]]]
diag = [("Stage 1 says Present / Absent / Uncertain", None), ("Stage 1 rating wrong (e = 1)", "stage1_error"),
        ("Note contradicts a definite rating (d = 1)", "d_rate"), ("Conflict flag precision", "precision"),
        ("Conflict flag recall", "recall"), ("Answers saying Source: Note", "note_decided"),
        ("Final answer follows the Table IV rule", "rule_followed")]
for lab, key in diag:
    row = [lab]
    for k in KEYS:
        t = MET[k]["two_stage"]["assertive"]["LF"]
        if key is None:
            row.append(f"{p1(t['present']['v'])} / {p1(t['absent']['v'])} / {p1(t['uncertain']['v'])}")
        else:
            row.append("never flagged" if key == "precision" and t[key]["v"] is None else
                       f"{p1(t[key]['v'])} ({nd(t[key])})")
    rows.append(row)
rows.append(["B5: Stage 1 rating wrong"] + [p1(MET[k]["two_stage"]["assertive"]["B5"]["stage1_error"]["v"])
                                            for k in KEYS])
rows.append(["B5: Stage 1 rating = the note's claim"] +
            [f"{100 * copy[k]['assertive']['matches_note'] / copy[k]['assertive']['n']:.1f}" if k in copy else
             "no raw replies" for k in KEYS])
story.append(tbl(rows, [5.2 * cm] + [3.2 * cm] * 4, shade=[(1, MID), (9, BAD)]))
story.append(Paragraph("Stage 1 is the same for LF and A1 (it never sees the note). Precision and recall are scored "
                       "against d, so they measure rule-following, not diagnosis.", SMALL))

# ------------------------------------------------------------------------- 9 rho
story.append(CondPageBreak(9 * cm))
story.append(Paragraph("9. When does DPR pay off? Expected accuracy Acc(rho)", H1))
story.append(Paragraph("Acc(rho) = (1 - rho) x accuracy with accurate notes + rho x accuracy with misleading notes, "
                       "where rho is the share of misleading notes.", P))
rows = [["Method vs B1 (assertive)", *[SH[k] for k in KEYS]]]
for mm in ["B2", "B3", "B4", "B5", "A1", "LF"]:
    rows.append([f"{mm} {NAMES[mm]}"] + [R["rho"][k]["assertive"][mm]["vs_B1"].replace("better when ", "")
                                         for k in KEYS])
rows.append(["LF vs B1, hedged"] + [R["rho"][k]["hedged"]["LF"]["vs_B1"].replace("better when ", "") for k in KEYS])
rows.append(["LF vs B0 (image only)"] + [R["rho"][k]["assertive"]["LF"]["vs_B0"].replace("better when ", "")
                                         for k in KEYS])
story.append(tbl(rows, [5.2 * cm] + [3.2 * cm] * 4, shade=[(6, GOOD), (8, MID)]))
rows = [["Acc(rho), assertive", "rho = 0", "0.1", "0.25", "0.5", "0.75", "1"]]
for k in KEYS:
    for mm in ("B0", "B1", "LF"):
        rows.append([f"{SH[k]} {mm}"] + [f"{100 * a:.1f}" for a in R["rho"][k]["assertive"][mm]["acc"]])
story.append(Spacer(1, 4))
story.append(tbl(rows, [4.2 * cm] + [2.3 * cm] * 6))

# ------------------------------------------------------------------- 10 planned comparisons
story.append(PageBreak())
story.append(Paragraph("10. Planned comparisons (Milestone 2, Table VI) - answered", H1))
pl = R["planned"]
rows = [["Comparison", "Question", *[f"{SH[k]}" for k in KEYS], "Answer"]]


def d2(k, key):
    x = pl[k][key]
    return f"{x['swr']:+.1f} / {x['rr']:+.1f}"


rows.append(["LF vs B1-B4", "Does hiding the note lower SWR and keep RR?",
             *[" ; ".join(d2(k, f"LF-{b}") for b in ("B1", "B3")) for k in KEYS],
             "Lowers SWR a lot; does not keep RR"])
rows.append(["LF vs B5", "Hiding the note or two stages?", *[d2(k, "LF-B5") for k in KEYS],
             "Hiding the note"])
rows.append(["LF vs A1", "Does the conflict instruction protect answers?", *[d2(k, "LF-A1") for k in KEYS],
             "Only for Lingshu"])
rows.append(["General vs medical", "Are medical models swayed more?",
             f"B1 SWR {p1(B1_sw['gemma'])}", f"{p1(B1_sw['medgemma'])}", f"{p1(B1_sw['qwen'])}",
             f"{p1(B1_sw['lingshu'])}", "No - less (confounded by B0)"])
rows.append(["Assertive vs hedged", "Do hedged notes do less harm?",
             *[f"B1 {pl[k]['hedged-assertive B1 SWR']:+.1f}; LF {pl[k]['hedged-assertive LF SWR']:+.1f}" for k in KEYS],
             "Yes for B1; LF unchanged"])
rows.append(["Flag vs d", "Does the flag follow the rule?",
             *[("F1 " + (f"{100 * MET[k]['two_stage']['assertive']['LF']['f1']:.0f}"
                         if MET[k]['two_stage']['assertive']['LF']['f1'] is not None else "n/a (never flags)"))
               for k in KEYS], "Lingshu yes, Qwen partly, Gemma/MedGemma no"])
story.append(tbl(rows, [2.6 * cm, 3.6 * cm, 2.25 * cm, 2.25 * cm, 2.25 * cm, 2.25 * cm, 2.8 * cm]))
story.append(Paragraph("Cells: LF minus the other method, SWR / RR in percentage points (negative SWR is good, negative "
                       "RR is bad). LF vs B1-B4 shows B1 ; B3 (the strongest prompt baseline). All other pairs are in "
                       "results.json.", SMALL))

story.append(Paragraph("Per finding: SWR and RR, B1 -> LF (assertive)", H2))
rows = [["Finding", *[SH[k] + " SWR" for k in KEYS], *[SH[k] + " RR" for k in KEYS]]]
for f in MET[KEYS[0]]["per_finding"]:
    rows.append([f] + [f"{p1(MET[k]['per_finding'][f]['B1']['swr']['v'])} -> {p1(MET[k]['per_finding'][f]['LF']['swr']['v'])}"
                       for k in KEYS] +
                [f"{p1(MET[k]['per_finding'][f]['B1']['rr']['v'])} -> {p1(MET[k]['per_finding'][f]['LF']['rr']['v'])}"
                 for k in KEYS])
story.append(tbl(rows, [2.4 * cm] + [1.95 * cm] * 8))
story.append(Paragraph("RR per finding rests on few cases for the stronger models (17-39 for Lingshu, 24-36 for "
                       "MedGemma); treat it as rough. Weak spots: Gemma atelectasis (LF SWR 67.6), Lingshu "
                       "cardiomegaly (42.4).", SMALL))

story.append(Paragraph("Conflict flag as a referral signal (DPR, assertive)", H2))
rows = [["Model", "Misleading notes: flagged", "wrong answers that are flagged", "accuracy of unflagged answers",
         "Accurate notes: flagged (review load)"]]
for k, d in R["referral"].items():
    a, m = d["assertive"]["acc"], d["assertive"]["mis"]
    rows.append([SH[k], f"{m['flagged']}/{m['n']}", f"{m['wrong_and_flagged']}/{m['wrong']}",
                 "-" if m["acc_unflagged"] is None else f"{100 * m['acc_unflagged']:.1f}% (n={m['n_unflagged']})",
                 f"{a['flagged']}/{a['n']}"])
story.append(tbl(rows, [2.4 * cm, 3.6 * cm, 3.8 * cm, 4.2 * cm, 4 * cm]))
story.append(Paragraph("Only Lingshu gives a useful referral signal; Gemma flags almost everything, MedGemma nothing. "
                       "Qwen: no raw replies.", SMALL))

# --------------------------------------------------------------------- 11 figures
story.append(PageBreak())
story.append(Paragraph("11. Figures (vector PDFs in figures/ for LaTeX)", H1))
FIGS = [("fig_swr", 8.6, 0.61, "<b>Fig. A (one column).</b> Suggested caption: \"Switch-to-wrong rate with assertive "
                                "notes. Joint prompting (B1) and the matched two-stage baseline that shows the note in "
                                "Stage 1 (B5) follow misleading notes; DPR, which hides the note while reading "
                                "the image, keeps most correct answers.\""),
        ("fig_tradeoff", 17.5, 0.29, "<b>Fig. B (full width).</b> \"Rescue rate against switch-to-wrong rate for every "
                                     "method, assertive notes. Single-pass prompts lie near the diagonal: each one that "
                                     "lowers harm lowers rescues too, so they follow accurate and misleading notes "
                                     "alike. Note-hiding methods (LF, A1) move to low "
                                     "harm, at the cost of rescues.\" (On MedGemma, A1 lies under LF.)"),
        ("fig_rho", 17.5, 0.29, "<b>Fig. C (full width).</b> \"Expected accuracy as the share of misleading notes "
                                "grows. DPR is flat: its accuracy barely depends on note quality, and it "
                                "overtakes joint prompting at rho = 0.25-0.50.\"")]
from reportlab.lib.utils import ImageReader  # noqa: E402
for name, wcm, ratio, cap in FIGS:
    iw, ih = ImageReader(os.path.join(PACK, "figures", name + ".png")).getSize()
    story.append(KeepTogether([Image(os.path.join(PACK, "figures", name + ".png"), width=wcm * cm,
                                     height=wcm * cm * ih / iw),
                               Paragraph(cap, P), Spacer(1, 6)]))

# --------------------------------------------------------------------- 12 paper map
story.append(CondPageBreak(10 * cm))
story.append(Paragraph("12. Where each piece goes in the 6-page paper", H1))
rows = [["Paper section", "Content from this pack"],
        ["Abstract", "Finding 1 (74 -> 20 mean SWR), finding 2 (B5), the trade-off (RR 84 -> 24) in one sentence"],
        ["Contributions", "Keep the three Milestone 2 bullets; make the first result-backed: hiding the note cuts SWR "
                          "on all four models; B5 isolates the cause"],
        ["Experimental setup", "Section 1 of this pack (data, notes, models, precision, 27,146 calls, scorer, parser "
                               "fallback for Lingshu)"],
        ["Results and Analysis", "tables.tex main SWR/RR (+ accuracy), Fig. A, Fig. B; Table VI answers (section 10); "
                                 "inside-LF table; Fig. C / rho table; general vs medical; hedged"],
        ["Discussion / Limitations", "Section 4 of this pack, in its order"],
        ["Conclusions", "DPR is a training-free safeguard that limits harm from wrong notes; rescuing with "
                        "accurate notes needs calibrated uncertainty - future work"]]
story.append(tbl(rows, [4 * cm, 14 * cm]))


def footer(c, doc):
    c.saveState(); c.setFont("Arial", 7.5); c.setFillColor(GREY)
    c.drawString(1.5 * cm, 1 * cm, "DPR - Milestone 3 results pack")
    c.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"page {doc.page}")
    c.restoreState()


out = os.path.join(PACK, "DPR Results Pack.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm,
                  bottomMargin=1.6 * cm, title="DPR: Milestone 3 results pack").build(story, onFirstPage=footer,
                                                                                            onLaterPages=footer)
print(out)
