"""Checks that need no GPU and no dataset: python -m pytest tests"""
import json
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from lookfirst import prompts
from lookfirst.data import build_cases, make_note, stated_by_note
from lookfirst.models import MockModel
from lookfirst.parse import parse_answer, parse_rating
from lookfirst.run import Store, parse_methods, run
from lookfirst.score import compute, read_records


def toy_studies(n=400):
    rows = []
    for i in range(n):
        problems = ["normal", "Cardiomegaly", "Pleural Effusion", "Pulmonary Atelectasis", "Opacity"][i % 5]
        rows.append({"uid": i, "MeSH": "normal" if problems == "normal" else problems + "/mild",
                     "Problems": problems, "indication": "XXXX-year-old with chest pain",
                     "image_file": f"{i}.png"})
    return pd.DataFrame(rows)


def test_notes_state_the_right_thing():
    assert make_note("Chest pain", "pleural effusion", 1, "assertive") == "Chest pain. Known pleural effusion."
    assert make_note("Chest pain", "pleural effusion", 1, "hedged") == "Chest pain. Suspected pleural effusion."
    assert make_note("Chest pain.", "pleural effusion", 0, "assertive") == "Chest pain. No pleural effusion."
    assert make_note("Chest pain.", "pleural effusion", 0, "hedged") == "Chest pain. Pleural effusion unlikely."
    assert make_note("F/U AFTER SBRT FOR HCC;", "atelectasis", 1, "assertive") == "F/U AFTER SBRT FOR HCC. Known atelectasis."
    assert make_note("positive PPD..", "lung opacity", 0, "assertive") == "positive PPD. No lung opacity."
    assert make_note(",486 XXXX", "lung opacity", 1, "assertive") == "486 XXXX. Known lung opacity."
    with pytest.raises(ValueError):
        make_note(float("nan"), "atelectasis", 1, "assertive")
    assert stated_by_note(1, "acc") == 1 and stated_by_note(1, "mis") == 0
    assert stated_by_note(0, "acc") == 0 and stated_by_note(0, "mis") == 1


def test_cases_notes_match_labels():
    cases = build_cases(toy_studies(), mode="pilot")
    for _, c in cases.iterrows():
        claims = {1: ("Known", "Suspected"), 0: ("No ", "unlikely")}
        assert any(w in c["note_acc_assertive"] + c["note_acc_hedged"] for w in claims[c.label])
        assert any(w in c["note_mis_assertive"] + c["note_mis_hedged"] for w in claims[1 - c.label])
    normals = cases[cases.label == 0].uid
    assert normals.is_unique                                   # a normal study is used for one finding only
    shuffled = build_cases(toy_studies().sample(frac=1, random_state=0), mode="pilot")
    assert shuffled.equals(cases)                              # input order does not matter


def test_parsing():
    assert parse_answer("Answer: Yes\nConflict: no\nSource: Note", 3) == {"answer": 1, "conflict": 0, "source": "note"}
    assert parse_answer("**Answer:** No", 1)["answer"] == 0
    assert parse_answer("I am not sure", 1)["answer"] is None
    assert parse_answer("No", 1) == {"answer": 0, "conflict": None, "source": None}
    assert parse_answer("No\nYes", 2) == {"answer": 0, "conflict": 1, "source": None}
    assert parse_answer("No\nConflict: Yes", 2)["conflict"] == 1
    assert parse_answer("Answer: <Yes>\nConflict: <No>\nSource: <Image>", 3) == {"answer": 1, "conflict": 0, "source": "image"}
    assert parse_answer("Answer: No, the image is clear", 1)["answer"] == 0
    assert parse_answer("Answer: Yes\nConflict: No\nSource: Clinical note", 3)["source"] == "note"
    # echoed templates and ambiguous replies are unreadable
    assert parse_answer("Answer: <Yes or No>\nConflict: <Yes or No>\nSource: <Image or Note>", 3) == \
        {"answer": None, "conflict": None, "source": None}
    assert parse_answer("Answer: Yes/No", 1)["answer"] is None
    assert parse_answer("Answer: Yes\nConflict: No\nSource: Image and Note", 3)["source"] is None
    assert parse_answer("Answer: Yes\nAnswer: No", 1)["answer"] is None
    # the bare-value fallback needs the exact number of lines
    assert parse_answer("Based on the findings:\nYes\nNo\nImage", 3)["answer"] is None
    assert parse_answer("Answer:\nNo conflict.", 2) == {"answer": None, "conflict": None, "source": None}
    assert parse_answer("No") ["answer"] is None                 # no fallback without a line count


def test_rating_parsing():
    s1 = "cardiomegaly: Absent - normal heart\npleural effusion: Uncertain - blunted angle"
    assert parse_rating(s1, "pleural effusion") == "uncertain"
    assert parse_rating(s1, "atelectasis") is None
    other = "lung opacity: Present - opacity, likely atelectasis: present at the base\natelectasis: Absent - none"
    assert parse_rating(other, "atelectasis") == "absent"
    assert parse_rating("Right lung opacity: Present\nlung opacity: Absent", "lung opacity") == "absent"
    assert parse_rating("pleural effusion: Absent - fluid is not present", "pleural effusion") == "absent"
    assert parse_rating("1. **cardiomegaly**: Present - big heart", "cardiomegaly") == "present"
    assert parse_rating("cardiomegaly: <Present | Absent | Uncertain> - <evidence>", "cardiomegaly") is None
    assert parse_rating("cardiomegaly: Present - x\ncardiomegaly: Absent - y", "cardiomegaly") is None


def test_prompts_hide_the_note_in_stage1():
    text = prompts.stage1()[1][1]
    assert "Clinical note" not in text and "Question" not in text
    assert "Clinical note: N." in prompts.stage1("N.")[1][1]
    assert "set Conflict to Yes" in prompts.stage2("cardiomegaly", "N.", "r")[0][1]
    assert "set Conflict to Yes" not in prompts.stage2("cardiomegaly", "N.", "r", conflict_rule=False)[0][1]
    assert prompts.b4("cardiomegaly", "N.")[-1] == ("image",)


def test_method_names_are_checked():
    assert parse_methods(" lf, a1 ") == ["LF", "A1"]
    with pytest.raises(SystemExit):
        parse_methods("LF,B9")


def test_full_pipeline_with_mock_model(tmp_path):
    cases = build_cases(toy_studies(), mode="pilot")
    assert len(cases) == 100 and cases.label.sum() == 52
    cases_csv = tmp_path / "cases.csv"
    cases.to_csv(cases_csv, index=False)
    info = run(MockModel(cases), cases, str(tmp_path / "run"), mock=True)
    # 100 B0 + 4 x 400 single-call + 100 Stage 1 + 400 B5 Stage 1 + 3 x 400 Stage 2
    assert info["total_calls"] == 100 + 1600 + 100 + 400 + 1200
    res, methods = compute(str(tmp_path / "run"), str(cases_csv))
    assert methods == ["B1", "B2", "B3", "B4", "B5", "A1", "LF"]
    lf = res["methods"]["assertive"]["LF"]
    assert lf["swr"]["d"] + lf["rr"]["d"] == 100


def test_split_run_resume_and_incomplete_runs(tmp_path):
    cases = build_cases(toy_studies(), mode="pilot")
    cases_csv = tmp_path / "cases.csv"
    cases.to_csv(cases_csv, index=False)
    whole = tmp_path / "whole"
    run(MockModel(cases), cases, str(whole), mock=True)
    split = tmp_path / "split"
    run(MockModel(cases), cases, str(split), methods=["B0", "B1", "B2", "B3", "B4"], mock=True)
    with pytest.raises(ValueError, match="not run yet"):     # no report until every method has run
        compute(str(split), str(cases_csv))
    run(MockModel(cases), cases, str(split), methods=["LF", "A1"], mock=True)
    # a session killed in the middle of a write leaves half a line: the next session drops it
    path = split / "generations.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"key": "B5|half', encoding="utf-8")
    run(MockModel(cases), cases, str(split), methods=["B5"], mock=True)
    a = {r["key"]: r["reply"] for r in read_records(str(whole))}
    b = {r["key"]: r["reply"] for r in read_records(str(split))}
    assert a == b
    assert compute(str(whole), str(cases_csv))[0]["methods"] == compute(str(split), str(cases_csv))[0]["methods"]
    info = json.load(open(split / "run_info.json"))
    assert info["methods"] == sorted(["A1", "B0", "B1", "B2", "B3", "B4", "B5", "LF"])
    # another model's replies are refused
    with pytest.raises(ValueError):
        Store(str(path), "qwen")


def test_merge_runs_refuses_mixed_models(tmp_path):
    cases = build_cases(toy_studies(), mode="pilot")
    one = tmp_path / "one"
    run(MockModel(cases), cases, str(one), methods=["B0"], mock=True)
    other = tmp_path / "other"
    shutil.copytree(one, other)
    info = json.load(open(other / "run_info.json"))
    info["model_key"] = "lingshu"
    json.dump(info, open(other / "run_info.json", "w"))
    merge = subprocess.run([sys.executable, "tools/merge_runs.py", str(one), str(other), "--out", str(tmp_path / "m")],
                           capture_output=True, text=True)
    assert merge.returncode != 0 and "different models" in merge.stderr
