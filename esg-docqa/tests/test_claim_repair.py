"""The second audit with a scripted model: code, not the model, decides what counts as shown."""
from docqa import claim_repair as R

PARAS = {3: "Trust investments, at fair value | 6,394,796 | 5,663,163", 7: "Insiders hold approximately 52% of our stock."}
CLAIM = "Trust investments rose 12.91% and insiders hold 32% of the stock."
FIND = lambda q, seen: {9: "Rent was 41 and 52."} if 9 not in seen else {}
SUM = "(6,394,796 - 5,663,163) / 5,663,163 * 100"
FIX = R.Fix(original="32%", replacement="52%", quote="approximately 52% of our stock", paragraph=7)


def look(outcome, sums=(), fix=None, missing=""):
    return R.Repair(reasoning="", sums=[R.Sum(claimed=c, arithmetic=a) for c, a in sums], outcome=outcome, missing=missing, fix=fix)


def play(answers, disputed=(), version="repair"):
    a, sent = R.Auditor({"generation": {"model": "m"}}, version), []
    a._ask = lambda prompt, user, schema, num_ctx: sent.append((prompt, user)) or answers.pop(0)
    return a.audit(CLAIM, dict(PARAS), list(disputed), FIND, lambda t: 8192), sent


def ruled(r):
    return R.Ruling(reason="", ruling=r)


def test_python_overrules_mental_arithmetic():
    out, _ = play([look("right", [("12.91%", SUM)])], ["12.91%"])
    assert (out["outcome"], out["why"]) == ("wrong", "sum")
    assert play([look("right", [("12.92%", SUM)])], ["12.92%"])[0]["outcome"] == "right"


def test_missing_sum_is_asked_for_without_leaking_a_result():
    out, sent = play([look("right"), look("right", [("12.92%", SUM)])], ["12.92%"])
    assert out["outcome"] == "right" and "No usable sum" in sent[1][1]


def test_invented_inputs_do_not_count():
    assert R.run_sum("(7,000 - 5,663,163) / 5,663,163", PARAS) is None
    assert R.run_sum("December 31, 2023", PARAS) is None
    assert round(R.run_sum(SUM + " = 12.91%", PARAS), 2) == 12.92


def test_correction_needs_a_real_quote_and_a_conflict():
    assert play([look("wrong", fix=FIX), ruled("contradicts")])[0]["outcome"] == "wrong"
    assert play([look("wrong", fix=FIX), ruled("consistent"), look("right")])[0]["outcome"] == "right"
    bad = FIX.model_copy(update={"quote": "insiders hold 50 percent"})
    out, sent = play([look("wrong", fix=bad)] * 3)
    assert out["outcome"] == "open" and all(p == "audit" for p, _ in sent)


def test_second_look_needs_no_proof_and_both_search():
    assert play([look("wrong")], version="second_look")[0]["why"] == "said"
    for v in ("repair", "second_look"):
        out, sent = play([look("evidence_missing", missing="rent"), look("right")], version=v)
        assert out["outcome"] == "right" and "Rent was 41" in sent[1][1]
