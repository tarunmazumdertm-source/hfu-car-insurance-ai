import re
from typing import Any

DAMAGE_TERMS = {
    "scratch": ["zerkratzt", "kratzer", "kratzen", "schramme", "scratch"],
    "dent": ["beule", "eingedrückt", "delle", "dent"],
    "crack": ["riss", "gerissen", "sprung", "gesprungen", "crack"],
    "glass_shatter": ["glassplitter", "scheibe zerbrochen", "glasbruch", "glass shatter"],
    "lamp_broken": ["scheinwerfer kaputt", "rücklicht kaputt", "lampe beschädigt", "leuchte", "lamp broken"],
    "tire_flat": ["reifen platt", "platten", "platt", "reifen beschädigt", "tire flat"],
}
PART_TERMS = {
    "door": ["tür", "tuere", "door"],
    "front_bumper": ["frontstoßstange", "vordere stoßstange", "front bumper"],
    "rear_bumper": ["heckstoßstange", "hintere stoßstange", "rear bumper"],
    "bumper": ["stoßstange", "stossstange", "bumper"],
    "hood": ["motorhaube", "hood"],
    "windshield": ["windschutzscheibe", "frontscheibe", "windshield"],
    "tire": ["reifen", "rad", "tire"],
    "headlight": ["scheinwerfer", "headlight"],
    "taillight": ["rücklicht", "taillight"],
}
SIDE_TERMS = {"left": ["linke", "links", "linken", "left"], "right": ["rechte", "rechts", "rechten", "right"]}

def _find_label(text: str, terms: dict[str, list[str]]) -> str | None:
    normalized = re.sub(r"\s+", " ", text.lower())
    for label, variants in terms.items():
        for variant in variants:
            if variant in normalized:
                return label
    return None

def extract_claim_fields(text: str) -> dict[str, Any]:
    """Transparent deterministic baseline. This is not a pretrained GBERT prediction."""
    return {
        "model_name": "german_keyword_baseline",
        "damage_type": _find_label(text, DAMAGE_TERMS),
        "vehicle_part": _find_label(text, PART_TERMS),
        "side": _find_label(text, SIDE_TERMS),
        "is_automated": False,
        "notes": ["Rule-based development baseline; replace with validated GBERT NER."],
    }
