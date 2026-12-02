from dataclasses import dataclass

@dataclass
class RoutingSignals:
    image_quality_pass: bool
    automated_visual_available: bool
    damage_supported: bool
    severity_within_limit: bool
    automated_text_available: bool
    image_text_consistency: str
    calibrated_confidence: float | None
    confidence_threshold: float | None
    explanation_checks_pass: bool
    simulated_policy_pass: bool

def route_claim(signals: RoutingSignals, auto_accept_enabled: bool = False) -> dict:
    """Fail-closed routing for a research prototype; never a real insurance decision."""
    reasons=[]
    if not signals.image_quality_pass: reasons.append("image quality checks did not pass")
    if not signals.automated_visual_available: reasons.append("automated visual model is unavailable")
    if not signals.damage_supported: reasons.append("damage evidence is not supported")
    if not signals.severity_within_limit: reasons.append("visual severity is missing or outside the prototype limit")
    if not signals.automated_text_available: reasons.append("validated automated text extraction is unavailable")
    if signals.image_text_consistency != "match": reasons.append(f"image-text consistency is {signals.image_text_consistency}")
    if signals.calibrated_confidence is None or signals.confidence_threshold is None:
        reasons.append("calibrated confidence threshold is not configured")
    elif signals.calibrated_confidence < signals.confidence_threshold:
        reasons.append("calibrated confidence is below the required threshold")
    if not signals.explanation_checks_pass: reasons.append("explanation reliability checks have not passed")
    if not signals.simulated_policy_pass: reasons.append("simulated policy rules did not pass")
    if not auto_accept_enabled: reasons.append("automatic acceptance is disabled by default")
    allowed=auto_accept_enabled and not reasons
    return {
        "route": "auto_accept_recommendation" if allowed else "human_review",
        "auto_accept_enabled": bool(auto_accept_enabled),
        "reasons": reasons or ["all configured prototype checks passed"],
        "is_real_insurance_decision": False,
    }
