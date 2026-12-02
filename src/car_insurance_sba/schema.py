from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Consistency = Literal["match", "partial", "mismatch", "unknown"]
Route = Literal["auto_accept_recommendation", "human_review"]

@dataclass
class ClaimInput:
    claim_id: str
    description_de: str
    image_path: str | None = None
    reported_damage_type: str | None = None
    reported_vehicle_part: str | None = None
    reported_side: str | None = None
    source: str = "user_upload"

@dataclass
class VisualEvidence:
    model_name: str
    damage_detected: bool | None = None
    damage_classes: list[str] = field(default_factory=list)
    confidence: float | None = None
    is_automated: bool = False
    notes: list[str] = field(default_factory=list)

@dataclass
class TextEvidence:
    model_name: str
    damage_type: str | None = None
    vehicle_part: str | None = None
    side: str | None = None
    is_automated: bool = False
    notes: list[str] = field(default_factory=list)

@dataclass
class FusionEvidence:
    model_name: str
    consistency: Consistency = "unknown"
    score: float | None = None
    is_automated: bool = False
    notes: list[str] = field(default_factory=list)

@dataclass
class ClaimAssessment:
    claim_id: str
    visual: VisualEvidence
    text: TextEvidence
    fusion: FusionEvidence
    decision: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
