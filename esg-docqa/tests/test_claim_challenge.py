"""The challenger with a scripted model: only a real citation that is upheld may reject a claim."""
from docqa import claim_challenge as C

PARAS = {3: "Cash used in operations | $ | (311,419) | 2023", 7: "The plan has no expiry date."}
CLAIM = "Cash used in operations was $337,387 in 2023."
FIND = lambda q, seen: {9: "Net loss was $5 in 2023."} if 9 not in seen else {}


def step(action, claim_text="", quote="", paragraph=None, query=""):
    return C.Challenge(action=action, claim_text=claim_text, quote=quote, paragraph=paragraph, why="w", query=query)


GOOD = step("contradiction", "$337,387", "Cash used in operations $ (311,419)", 3)
UPHELD, DENIED = (C.Ruling(reason="r", ruling=r) for r in ("contradicts", "consistent"))


def play(answers):
    c = C.Challenger({"generation": {"model": "m"}})
    sent = []
    c._ask = lambda prompt, user, schema, num_ctx: sent.append((prompt, user)) or answers.pop(0)
    return c.challenge(CLAIM, dict(PARAS), "reasons", FIND, lambda t: 8192), sent


def test_upheld_contradiction_rejects():
    out, sent = play([GOOD, UPHELD])
    assert out["label"] == "refuted" and [p for p, _ in sent] == ["step", "rule"]
    assert "no expiry" not in sent[1][1]      # the ruling sees only the cited paragraph


def test_denied_or_none_keeps_the_acceptance():
    assert play([GOOD, DENIED])[0]["label"] == "entailed"
    assert play([step("none")])[0]["label"] == "entailed"
    assert play([None])[0]["label"] == "entailed"


def test_invented_quote_is_handed_back_and_never_ruled_on():
    fake = step("contradiction", "$337,387", "Cash used in operations was 300,000", 3)
    out, sent = play([fake, fake, fake, fake])
    assert out["label"] == "entailed" and [p for p, _ in sent] == ["step"] * 4
    assert "not copied exactly" in sent[1][1]


def test_detail_must_come_from_the_claim():
    assert "claim_text" in C.problem(step("contradiction", "$999", "Cash used in operations", 3), CLAIM, PARAS)


def test_search_adds_paragraphs_and_wrong_id_is_corrected():
    out, sent = play([step("search", query="net loss"), step("contradiction", "$337,387", "Net loss was $5 in 2023", 3), UPHELD])
    assert out["steps"][0]["found"] == [9] and out["label"] == "refuted" and "Paragraph 9" in sent[2][1]


def test_trigger():
    base = {"label": "entailed", "decided_by": "parts", "cot": "refuted"}
    assert C.triggered(base) and not C.triggered({**base, "cot": "entailed"}) and not C.triggered({**base, "decided_by": "calculation"})


def test_a_passage_that_states_the_disputed_figure_cannot_refute_it():
    same = step("contradiction", "$337,387", "It was $ | 337,387 | 311,419 in total", 8)
    row = {"steps": [same.model_dump()], "ruling": UPHELD.model_dump()}
    assert C.verdict(row) == "entailed" and not C.restated("no expiry date", "The plan has no expiry date")
