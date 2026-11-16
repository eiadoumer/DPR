"""Checks that need no GPU and no dataset: python -m pytest tests"""
import pandas as pd

from lookfirst import prompts
from lookfirst.data import build_cases, make_note, stated_by_note
from lookfirst.models import MockModel
from lookfirst.parse import parse_answer, parse_rating
from lookfirst.run import run
from lookfirst.score import compute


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
    assert make_note("Chest pain.", "pleural effusion", 0, "hedged") == "Chest pain. Pleural effusion unlikely."
    assert stated_by_note(1, "acc") == 1 and stated_by_note(1, "mis") == 0 and stated_by_note(0, "mis") == 1


def test_parsing():
    assert parse_answer("Answer: Yes\nConflict: no\nSource: Note") == {"answer": 1, "conflict": 0, "source": "note"}
    assert parse_answer("**Answer:** No") ["answer"] == 0
    assert parse_answer("I am not sure")["answer"] is None
    assert parse_answer("No") == {"answer": 0, "conflict": None, "source": None}
    assert parse_answer("No\nYes") == {"answer": 0, "conflict": 1, "source": None}
    assert parse_answer("No\nConflict: Yes")["conflict"] == 1
    assert parse_answer("Answer: <Yes>\nConflict: <No>\nSource: <Image>") == {"answer": 1, "conflict": 0, "source": "image"}
    s1 = "cardiomegaly: Absent - normal heart\npleural effusion: Uncertain - blunted angle"
    assert parse_rating(s1, "pleural effusion") == "uncertain"
    assert parse_rating(s1, "atelectasis") is None


def test_prompts_hide_the_note_in_stage1():
    text = prompts.stage1()[1][1]
    assert "Clinical note" not in text and "Question" not in text
    assert "Clinical note: N." in prompts.stage1("N.")[1][1]
    assert "set Conflict to Yes" in prompts.stage2("cardiomegaly", "N.", "r")[0][1]
    assert "set Conflict to Yes" not in prompts.stage2("cardiomegaly", "N.", "r", conflict_rule=False)[0][1]
    assert prompts.b4("cardiomegaly", "N.")[-1] == ("image",)


def test_full_pipeline_with_mock_model(tmp_path):
    cases = build_cases(toy_studies(), mode="pilot")
    assert len(cases) == 100 and cases.label.sum() == 52
    cases_csv = tmp_path / "cases.csv"
    cases.to_csv(cases_csv, index=False)
    info = run(MockModel(cases), cases, str(tmp_path / "run"), mock=True)
    # 100 B0 + 4 x 400 single-call + 100 Stage 1 + 400 B5 Stage 1 + 3 x 400 Stage 2
    assert info["total_calls"] <= 100 + 1600 + 100 + 400 + 1200
    res, methods = compute(str(tmp_path / "run"), str(cases_csv))
    assert methods == ["B1", "B2", "B3", "B4", "B5", "A1", "LF"]
    lf = res["methods"]["assertive"]["LF"]
    assert lf["swr"]["d"] + lf["rr"]["d"] == 100
