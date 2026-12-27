"""Both arms continue from the same state; only the message differs, and only 'told' names the result."""
from docqa import claim_repair as R
from evaluation import feedback_study as S

PARAS = {3: "Trust investments | 6,394,796 | 5,663,163"}
SUM = "(6,394,796 - 5,663,163) / 5,663,163 * 100"
LOOK = lambda o, a=SUM: R.Look(reasoning="", sums=[R.Sum(claimed="12.91%", arithmetic=a)], outcome=o, missing="")


def play(answers, arm, turns=2, notes=()):
    a, sent = R.Auditor({"generation": {"model": "m"}}, "second_look"), []
    a._ask = lambda p, user, schema, ctx: sent.append(user) or answers.pop(0)
    return S.go(a, "It rose 12.91%.", PARAS, notes, ["12.91%"], lambda q, s: {}, lambda t: 8192, turns, arm), sent


def test_first_mismatch_hands_back_the_state():
    out, _ = play([LOOK("right")], None)
    assert out["end"] == "mismatch" and out["rows"][0]["state"] == "mismatch"


def test_only_told_sees_the_result():
    rows = play([LOOK("right")], None)[0]["rows"]
    assert "12.9192" in S.feedback("told", rows) and "not the claimed" in S.feedback("told", rows)
    assert S.feedback("neutral", rows) == S.AGAIN and S.AGAIN in S.feedback("told", rows)


def test_arms_get_the_same_turns():
    for arm in ("told", "neutral"):
        out, sent = play([LOOK("right"), LOOK("right")], arm)
        assert out["end"] == "turns used" and len(sent) == 2
    assert play([LOOK("wrong")], "told")[0]["end"] == "wrong"
