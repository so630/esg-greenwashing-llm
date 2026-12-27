"""The second look with a scripted model: code, not the model, decides what counts as shown."""
from docqa import second_look as R

PARAS = {3: "Trust investments, at fair value | 6,394,796 | 5,663,163", 7: "Insiders hold approximately 52% of our stock."}
CLAIM = "Trust investments rose 12.91% and insiders hold 32% of the stock."
FIND = lambda q, seen: {9: "Rent was 41 and 52."} if 9 not in seen else {}
SUM = "(6,394,796 - 5,663,163) / 5,663,163 * 100"


def look(outcome, sums=(), missing=""):
    return R.Look(reasoning="", sums=[R.Sum(claimed=c, arithmetic=a) for c, a in sums], outcome=outcome, missing=missing)


def play(answers, disputed=()):
    a, sent = R.SecondLook({"generation": {"model": "m"}}), []
    a._ask = lambda user, num_ctx: sent.append(user) or answers.pop(0)
    return a.audit(CLAIM, dict(PARAS), list(disputed), FIND, lambda t: 8192), sent


def test_python_overrules_mental_arithmetic():
    out, _ = play([look("right", [("12.91%", SUM)])], ["12.91%"])
    assert (out["outcome"], out["why"]) == ("wrong", "sum")
    assert play([look("right", [("12.92%", SUM)])], ["12.92%"])[0]["outcome"] == "right"


def test_missing_sum_is_asked_for_without_leaking_a_result():
    out, sent = play([look("right"), look("right", [("12.92%", SUM)])], ["12.92%"])
    assert out["outcome"] == "right" and "No usable sum" in sent[1]


def test_invented_inputs_do_not_count():
    assert R.run_sum("(7,000 - 5,663,163) / 5,663,163", PARAS) is None
    assert R.run_sum("December 31, 2023", PARAS) is None
    assert round(R.run_sum(SUM + " = 12.91%", PARAS), 2) == 12.92


def test_wrong_ends_it_and_missing_evidence_searches():
    assert play([look("wrong")])[0]["why"] == "said"
    out, sent = play([look("evidence_missing", missing="rent"), look("right")])
    assert out["outcome"] == "right" and "Rent was 41" in sent[1]
