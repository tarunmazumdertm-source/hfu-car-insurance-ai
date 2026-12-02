from PIL import Image
from .decision import RoutingSignals, route_claim
from .image_quality import inspect_image_quality
from .schema import ClaimInput
from .text_extraction import extract_claim_fields

def run_baseline_assessment(claim: ClaimInput, image: Image.Image, manual_visual_class: str | None = None, automated_visual: dict | None = None, text_override: dict | None = None, fusion_override: dict | None = None) -> dict:
    quality=inspect_image_quality(image)
    text=text_override or extract_claim_fields(claim.description_de)
    if automated_visual is not None:
        visual=dict(automated_visual); visual.setdefault("is_automated",True)
    else:
        visual={"model_name":"manual_demo_input","damage_detected":bool(manual_visual_class),"damage_classes":[manual_visual_class] if manual_visual_class else [],"is_automated":False,"notes":["Manual visual label for UI smoke testing; not a model prediction."]}
    image_classes=visual.get("damage_classes",[]) or []
    text_damage=text.get("damage_type")
    if fusion_override is not None:
        fusion=dict(fusion_override)
    else:
        consistency="match" if image_classes and text_damage and text_damage in image_classes else ("mismatch" if image_classes and text_damage else "unknown")
        fusion={"model_name":"deterministic_label_comparison","consistency":consistency,"score":None,"is_automated":False,"notes":["Label comparison baseline; not a trained multimodal fusion prediction."]}
    decision=route_claim(RoutingSignals(
        image_quality_pass=quality["passed_basic_checks"],
        automated_visual_available=bool(visual.get("is_automated")),
        damage_supported=bool(image_classes),
        severity_within_limit=False,
        automated_text_available=bool(text.get("is_automated")),
        image_text_consistency=fusion.get("consistency","unknown"),
        calibrated_confidence=fusion.get("calibrated_confidence"),
        confidence_threshold=None,
        explanation_checks_pass=False,
        simulated_policy_pass=False,
    ),auto_accept_enabled=False)
    return {"claim_id":claim.claim_id,"image_quality":quality,"visual_evidence":visual,"text_extraction":text,"fusion":fusion,"decision":decision}
