from PIL import Image
from car_insurance_sba.schema import ClaimInput
from car_insurance_sba.pipeline import run_baseline_assessment

def test_baseline_pipeline_fails_closed():
    claim = ClaimInput("T-1", "Die linke Tür wurde zerkratzt.")
    result = run_baseline_assessment(claim, Image.new("RGB", (300, 300), "gray"), "scratch")
    assert result["text_extraction"]["damage_type"] == "scratch"
    assert result["fusion"]["consistency"] == "match"
    assert result["decision"]["route"] == "human_review"


def test_pipeline_propagates_fusion_confidence_but_still_fails_closed():
    claim = ClaimInput("T-2", "Die linke Tür wurde zerkratzt.")
    image = Image.new("RGB", (300, 300), "gray")
    fusion = {"model_name": "test_fusion", "consistency": "match", "calibrated_confidence": 0.99, "is_automated": True}
    result = run_baseline_assessment(claim, image, automated_visual={"model_name": "test", "damage_classes": ["scratch"], "is_automated": True}, text_override={"model_name": "test", "damage_type": "scratch", "is_automated": True}, fusion_override=fusion)
    assert result["fusion"]["calibrated_confidence"] == 0.99
    assert result["decision"]["route"] == "human_review"
    assert any("threshold is not configured" in reason for reason in result["decision"]["reasons"])
