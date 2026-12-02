from car_insurance_sba.decision import RoutingSignals, route_claim

def good_signals():
    return RoutingSignals(True, True, True, True, True, "match", 0.99, 0.95, True, True)

def test_default_is_human_review_even_if_signals_pass():
    out = route_claim(good_signals())
    assert out["route"] == "human_review"
    assert "disabled" in " ".join(out["reasons"])

def test_any_failed_gate_is_human_review():
    s = good_signals(); s.image_text_consistency = "mismatch"
    out = route_claim(s, auto_accept_enabled=True)
    assert out["route"] == "human_review"

def test_enabled_requires_all_signals():
    out = route_claim(good_signals(), auto_accept_enabled=True)
    assert out["route"] == "auto_accept_recommendation"
    assert out["is_real_insurance_decision"] is False
