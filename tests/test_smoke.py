"""End-to-end smoke test on synthetic data (no real competition data, no model download)."""
import json

import pandas as pd
import pytest

from zindi_qa.cli import main
from zindi_qa.llm import BudgetExceeded, BudgetGuard, EchoLLM


@pytest.fixture
def fake_data(tmp_path):
    d = tmp_path / "data"
    (d / "sources").mkdir(parents=True)
    pd.DataFrame({"Building": ["School 5", "Clinic 2"], "Heated_area_m2": ["3200", "1450"], "Heat_kWh": ["480000", "260000"]}).to_csv(
        d / "sources" / "SRC_aa11_buildings.csv", index=False
    )
    (d / "sources" / "SRC_bb22_parks.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": "T1", "properties": {"species": "Tilia cordata", "dbh_cm": 35}, "geometry": {"type": "Point", "coordinates": [26.25, 50.62]}}]}))
    pd.DataFrame({"Source_ID": ["SRC_aa11", "SRC_bb22"], "File": ["sources/SRC_aa11_buildings.csv", "sources/SRC_bb22_parks.geojson"],
                  "Original_File": ["buildings.csv", "parks.geojson"]}).to_csv(d / "SourceManifest.csv", index=False)
    qs = pd.DataFrame({
        "ID": ["Q1", "Q2"],
        "Question": ["What is the heated area of School 5?", "Which species is tree T1?"],
        "Context": ["2025 snapshot", ""],
        "Source_IDs": ["SRC_aa11", "SRC_bb22"],
        "Domain": ["energy", "greenery"],
        "Answer": ["3200 m2", "Tilia cordata"],
        "Evidence": ["SRC_aa11 row 2", "SRC_bb22 feature 0"],
    })
    qs.to_csv(d / "Train.csv", index=False)
    qs.drop(columns=["Answer", "Evidence"]).to_csv(d / "Test.csv", index=False)
    return d


def test_eval_and_submit(fake_data, tmp_path, capsys):
    out = tmp_path / "out"
    main(["eval", "--data", str(fake_data), "--out", str(out), "--mode", "rag"])
    main(["submit", "--data", str(fake_data), "--out", str(out), "--mode", "rag"])
    subs = list(out.glob("sub_*/submission.md"))
    assert subs, "no submission written"
    md = subs[0].read_text(encoding="utf-8")
    assert md.startswith("# Submission")
    assert md.count("\n## Q1\n") == 1 and md.count("\n## Q2\n") == 1 and md.count("### Evidence") == 2
    assert "- SRC_aa11 | buildings.csv, rows 2-3" in md


def test_spreadsheet_cell_locators(tmp_path):
    from zindi_qa.parsers import col_letter, parse_source

    assert [col_letter(i) for i in (0, 25, 26, 27)] == ["A", "Z", "AA", "AB"]
    p = tmp_path / "SRC_cc33__energy.xlsx"
    pd.DataFrame([["City", "2023", "2024"], ["Helsinki", 13245.5, 14669.86]]).to_excel(p, header=False, index=False, sheet_name="Tulokset")
    ps = parse_source("SRC_cc33", p, "energy.xlsx")
    assert "C2=14669.86" in ps.chunks[0].text and ps.chunks[0].locator == "energy.xlsx, sheet Tulokset, rows 1-2"


def test_budget_guard():
    g = BudgetGuard("q", max_calls=2, max_tokens=100)
    llm = EchoLLM()
    msgs = [{"role": "user", "content": "SOURCES:\n[SRC_x p.1] hello"}]
    llm.chat(msgs, g)
    llm.chat(msgs, g)
    with pytest.raises(BudgetExceeded):
        llm.chat(msgs, g)


class ScriptedLLM:
    """Fake model: returns canned replies in order, but goes through the real BudgetGuard."""

    name = "scripted"
    thinking = False

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, guard, max_new_tokens=512, purpose="", think=None, sample=False):
        guard.check(max_new_tokens)
        text = self.replies.pop(0)
        guard.record(len(text.split()), purpose)
        return text


def test_llm_retries_shorter_prompt_after_gpu_oom():
    """A Kaggle T4 ran out of memory on long prompts: the backend must cut the prompt and retry, not crash."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from zindi_qa.llm import TransformersLLM

    class Tok:
        def __call__(self, text, return_tensors=None):
            return {"input_ids": torch.arange(len(text.split())).unsqueeze(0)}

    llm = TransformersLLM.__new__(TransformersLLM)  # no model download
    llm.tok, llm.torch, llm.model = Tok(), torch, SimpleNamespace(device="cpu")
    seen = []

    def fake_gen_ids(ids, max_new_tokens, sample):
        seen.append(ids.shape[1])
        if len(seen) < 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return "ok", 1

    llm._gen_ids = fake_gen_ids
    assert llm._gen("word " * 1000, 5, sample=False) == ("ok", 1)
    assert seen[0] == 1000 and seen[0] > seen[1] > seen[2]


def test_agent_runs_code_and_fixes_errors(fake_data, tmp_path):
    from zindi_qa.agent import answer_question
    from zindi_qa.data_io import load_manifest, load_questions
    from zindi_qa.pipeline import Corpus

    q = load_questions(fake_data / "Train.csv")[0]
    corpus = Corpus(load_manifest(fake_data / "SourceManifest.csv"), fake_data / "sources")
    llm = ScriptedLLM([
        "```python\nprint(undefined_name)\n```",  # first attempt fails -> retry
        "```python\ndf = table('buildings.csv')\nr = df[df.Building == 'School 5'].iloc[0]\nprint('buildings.csv row 2 Heated_area_m2 =', r.Heated_area_m2)\n```",
        '{"answer": "School 5 has a heated area of 3200 m2.", "evidence": ["buildings.csv, row 2 | Heated_area_m2 = 3200"]}',
    ])
    a, guard, trace = answer_question(q, corpus, llm, tmp_path / "work")
    assert guard.calls == 3 and a.error is None
    assert "NameError" in trace.attempts[0]["err"]
    assert "Heated_area_m2 = 3200" in trace.attempts[1]["out"]
    assert a.answer.startswith("School 5") and a.evidence[0].startswith("SRC_aa11 | ")


@pytest.fixture
def stacked_workbook(tmp_path):
    """Two stacked city blocks, like the Helsinki-region energy workbook (row labels repeat under each city)."""
    from zindi_qa import tools

    p = tmp_path / "SRC_dd44__energy.xlsx"
    rows = [["Energy (GWh)", None, None, None], ["Helsinki", 1990, 2023, 2024], ["Housing", 10.0, 40.0, 44.0],
            ["Total", 30.0, 100.0, 110.0], ["Espoo", 1990, 2023, 2024], ["Housing", 5.0, 20.0, 21.0],
            ["Total", 9.0, 50.0, 60.0], ["Note", None, "[z]", None]]
    pd.DataFrame(rows).to_excel(p, header=False, index=False, sheet_name="Data")
    csv = tmp_path / "SRC_ee55__trees.csv"
    csv.write_text("wkt_geom,reference\n\"Point (1 2)\",T1\n\"Point (3 4)\",T2\n", encoding="utf-8")
    tools.register({"SRC_dd44": (p, "energy.xlsx"), "SRC_ee55": (csv, "trees.csv")})
    return p


def test_cell_and_lookup_accept_labels_in_any_order(stacked_workbook):
    from zindi_qa.tools import LabelNotFound, cell, lookup

    assert lookup("energy.xlsx", "Data", "Total", 2024, below="Espoo") == ("D7", 60.0)
    assert lookup("energy.xlsx", "Data", 2024, "Total", below="Espoo") == ("D7", 60.0)  # swapped labels
    assert cell("energy.xlsx", "Data", "Total", 2023, below="Helsinki") == 100.0
    assert cell("energy.xlsx", "Data", "C4") == 100.0 and cell("energy.xlsx", "Data", "C4", True) == 100.0
    assert cell("energy.xlsx", "Data", "C8") == "[z]"  # markers stay text, never 0
    with pytest.raises(ValueError, match="not a cell address"):
        cell("energy.xlsx", "Data", "Total")
    with pytest.raises(ValueError, match="EMPTY"):
        cell("energy.xlsx", "Data", "D8")
    with pytest.raises(LabelNotFound, match="Did you mean"):
        lookup("energy.xlsx", "Data", "Totals", 2024)
    with pytest.raises(TypeError, match=r"table\('trees.csv'\)"):
        cell("trees.csv", "trees", "A1")


def test_sheet_index_shows_question_columns(stacked_workbook):
    from zindi_qa import agent, tools
    from zindi_qa.retrieval import tokenize

    q_tokens = set(tokenize("How much did Espoo's total rise from 2023 to 2024?")) - agent._STOP
    idx = "\n".join(agent.sheet_index(tools.sheet("energy.xlsx", "Data"), q_tokens))
    assert "question columns: C=2023, D=2024" in idx
    assert "row 7: A7=Total | C7(2023)=50; D7(2024)=60" in idx
    assert "B7" not in idx  # the 1990 column is not shown for rows that have question columns
    assert "geometry column 'wkt_geom': POINT" in agent.csv_card("trees.csv")


def test_cut_off_code_and_broken_json_are_salvaged():
    from zindi_qa.agent import extract_code
    from zindi_qa.pipeline import parse_reply

    code = extract_code("```python\nx = 1\nprint('x =', x)\nprint(f'unfinished {x")
    assert code.startswith("x = 1") and "unfinished" not in code and "cut off" in code
    compile(code, "snippet", "exec")
    ans, ev = parse_reply('{"answer": "Total rose by 8.07%", and housing by 0.25%.", "evidence": ["energy.xlsx, sheet Data, cell D4", "x"]}')
    assert ans == "Total rose by 8.07%, and housing by 0.25%." and ev == ["energy.xlsx, sheet Data, cell D4", "x"]


def test_tokenize_matches_plurals():
    from zindi_qa.retrieval import tokenize

    assert tokenize("Passenger kilometres, journeys and cities") == ["passenger", "kilometre", "journey", "and", "city"]
    assert tokenize("bus class") == ["bus", "class"]


def test_label_mixed_with_address_gets_a_clear_error(stacked_workbook):
    from zindi_qa.tools import LabelNotFound, cell

    with pytest.raises(LabelNotFound, match=r"'C4' is a cell address, not a label.*below='Helsinki'"):
        cell("energy.xlsx", "Data", "Helsinki", "C4")


def test_text_cells_explain_arithmetic_mistakes(stacked_workbook):
    from zindi_qa.pipeline import parse_reply
    from zindi_qa.tools import cell, lookup

    label = cell("energy.xlsx", "Data", "A4")
    assert label == "Total" and "z" not in label and f"{label}" == "Total"
    with pytest.raises(TypeError, match="A4 in Data holds the text 'Total', not a number"):
        _ = 100.0 / label
    with pytest.raises(TypeError, match="NOT zero"):
        _ = lookup("energy.xlsx", "Data", "Note", 2023)[1] - 1
    ans, ev = parse_reply('{"answer": "Helsinki share: 45.45%", "Espoo share: 51.09%"},\n{"evidence": ["x.xlsx, cell AA24"]}')
    assert ans == "Helsinki share: 45.45%" and ev == ["x.xlsx, cell AA24"]
