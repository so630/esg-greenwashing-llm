"""The recalculation loop, with a scripted model: what each mode shows it, and what counts as settled."""
import pytest

from docqa import claim_agent as A
from docqa.claim_check import Operand

PARAS = {3: "Revenue | 2023 | 1,250 | 2022 | 1,000", 4: "Costs | 2023 | 900 | 2022 | 800"}
CLAIM = "Revenue rose 25.0% in 2023."


def op(name, value, paragraph=3):
    return Operand(name=name, value=value, paragraph=paragraph, quote="q")


GOOD = A.Derivation(operands=[op("rev_2023", "1,250"), op("rev_2022", "1,000")], formula="(rev_2023-rev_2022)/rev_2022*100")
WRONG = A.Derivation(operands=[op("costs_2023", "900", 4), op("costs_2022", "800", 4)], formula="(costs_2023-costs_2022)/costs_2022*100")
UNUSABLE = A.Derivation(operands=[op("rev_2023", "7,777"), op("rev_2022", "1,000")], formula="rev_2023/rev_2022")


@pytest.fixture
def agent(monkeypatch):
    def make(answers):
        a = A.ClaimAgent({"generation": {"model": "m"}})
        sent = []
        a._ask = lambda prompt, user, schema, num_ctx, max_tokens=1024: sent.append((prompt, user)) or answers.pop(0)
        return a, sent
    return make


def now(holds, computed):
    return {"calculation": {"operands": [op("costs_2023", "900", 4).model_dump()], "other_assertions": True}, "parts": None,
            "results": [{"claimed": "25.0%", "relation": "equal", "formula": "a - b", "computed": computed, "holds": holds}]}


def test_mask_hides_whole_figures_only():
    assert A.mask_figure("up 5% to 1,205 from 1,148, or 5%", "5%") == "up [?]% to 1,205 from 1,148, or [?]%"
    assert A.mask_figure("sales of $1,205 million", "$1,205 million") == "sales of $[?] million"


def test_blind_never_sees_the_claimed_figure_or_the_outcome(agent):
    a, sent = agent([UNUSABLE, GOOD])
    results, attempts = a.recalculate(now(False, 12.5), PARAS, CLAIM, "blind", 8192)
    assert results[0]["holds"] is True and len(attempts) == 2
    for _, user in sent:
        assert "25.0" not in user and "12.5" not in user and "match" not in user


def test_blind_stops_at_its_first_usable_answer(agent):
    a, sent = agent([WRONG, GOOD])
    results, _ = a.recalculate(now(False, 12.0), PARAS, CLAIM, "blind", 8192)
    assert results[0]["holds"] is False and len(sent) == 1


def test_open_is_told_of_the_mismatch_and_tries_again(agent):
    a, sent = agent([WRONG, GOOD])
    results, _ = a.recalculate(now(False, 99.0), PARAS, CLAIM, "open", 8192)
    assert results[0]["holds"] is True and len(sent) == 2
    assert "25.0%" in sent[0][1] and "99" in sent[0][1] and "12.5" in sent[1][1]


def test_unusable_answers_keep_the_first_result(agent):
    a, _ = agent([UNUSABLE, UNUSABLE])
    results, _ = a.recalculate(now(False, 12.5), PARAS, CLAIM, "blind", 8192)
    assert results[0]["holds"] is False and results[0]["computed"] == 12.5


def test_a_check_that_holds_is_left_alone(agent):
    a, sent = agent([])
    assert a.recalculate(now(True, 25.0), PARAS, CLAIM, "open", 8192)[1] == [] and sent == []


def test_search_adds_paragraphs_and_stops_when_asked(agent):
    a, sent = agent([A.Step(action="search", query="revenue"), A.Step(action="stop", query="")])
    a.checks = lambda paras, claim, num_ctx: now(None, None)
    state, paras, steps = a.search(now(None, None), {4: PARAS[4]}, CLAIM, lambda q, seen: {3: PARAS[3]}, lambda t: 8192)
    assert list(paras) == [4, 3] and [s["action"] for s in steps] == ["search", "stop"]
    assert "Queries already tried: revenue" in sent[1][1]


def test_figures_the_claim_only_repeats_start_nothing():
    row = {"claimed": "25.0%", "relation": "equal", "formula": "rate_2023", "computed": None, "holds": None}
    assert A.open_points([row], None) == [] and A.to_recalculate([row], CLAIM) == []


def test_a_repeated_query_ends_the_search(agent):
    a, _ = agent([A.Step(action="search", query="revenue"), A.Step(action="search", query="revenue")])
    a.checks = lambda paras, claim, num_ctx: now(None, None)
    _, _, steps = a.search(now(None, None), {4: PARAS[4]}, CLAIM, lambda q, seen: {3: PARAS[3]}, lambda t: 8192)
    assert [s["action"] for s in steps] == ["search", "stop"]
