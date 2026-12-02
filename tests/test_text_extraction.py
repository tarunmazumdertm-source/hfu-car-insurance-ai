from car_insurance_sba.text_extraction import extract_claim_fields

def test_german_claim_extraction_baseline():
    out = extract_claim_fields("Die linke Tür wurde zerkratzt.")
    assert out["damage_type"] == "scratch"
    assert out["vehicle_part"] == "door"
    assert out["side"] == "left"
    assert out["is_automated"] is False
