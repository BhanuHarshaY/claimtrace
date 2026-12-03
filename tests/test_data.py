from claimtrace.data import parse_claims


def test_numbered_dependent_and_independent():
    claims = parse_claims(["1 . A wheel comprising a rim.", "2 . The wheel of claim 1 , wherein x."])
    assert [(c.num, c.dependent, c.headless) for c in claims] == [(1, False, False), (2, True, False)]
    assert claims[0].text == "A wheel comprising a rim."


def test_dependency_phrasings():
    items = ["3 . The tire according to claim 1 , wherein x.", "4 . The tire as claimed in claim 2 , y."]
    assert all(c.dependent for c in parse_claims(items))


def test_headless_keeps_text_and_has_no_number():
    [claim] = parse_claims(["an axle body, having a middle segment;"])
    assert claim.headless and claim.num is None and claim.dependent is None
    assert claim.text == "an axle body, having a middle segment;"


def test_cancelled_items_dropped_in_all_forms():
    items = ["1 - 5 . (canceled)", "1 .- 15 . (canceled)", "17 . (canceled)", "1 - 15 : (canceled)",
             "1 - 10 (canceled)", "2 . (Cancelled)", "18 . A tire."]
    assert [c.num for c in parse_claims(items)] == [18]


def test_decimal_at_start_is_not_a_claim_number():
    [claim] = parse_claims(["1.5 mm or more of tread depth."])
    assert claim.headless
