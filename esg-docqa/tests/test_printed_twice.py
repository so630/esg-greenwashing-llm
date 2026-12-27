from evaluation.printed_twice import differ, matches, rounds_to


def test_rounds_to_needs_a_coarser_version_of_the_same_figure():
    assert rounds_to(6548, "6.5", 6, 3)
    assert not rounds_to(6500, "6.5", 6, 3)     # the same figure, not a second version
    assert not rounds_to(6448, "6.5", 6, 3)


def test_match_needs_both_amounts_and_the_label():
    rows = [("Research and development", ["6,548", "5,584"])]
    hit = matches(["Research costs were $6.5 million compared to $5.6 million, up 17%"], rows)
    assert len(hit) == 1 and differ(hit[0], 2) and differ(hit[0], 0)
    assert not matches(["Research costs were $6.5 million compared to $5.7 million"], rows)
    assert not matches(["Marketing was $6.5 million compared to $5.6 million"], rows)
