import torch
from ..device import get_device
from ..models.gbert import ID2LABEL
from ..text_extraction import extract_claim_fields

class GBertNERPredictor:
    def __init__(self, checkpoint: str, device=None):
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        self.checkpoint = str(checkpoint)
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForTokenClassification.from_pretrained(self.checkpoint).to(self.device).eval()

    @torch.no_grad()
    def predict(self, text: str):
        batch = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=192)
        offsets = batch.pop("offset_mapping")[0].tolist()
        batch = {k: v.to(self.device) for k, v in batch.items()}
        pred = self.model(**batch).logits.argmax(-1)[0].detach().cpu().tolist()
        entities = {"DAMAGE": [], "PART": [], "SIDE": []}
        current_type = None; current_start = None; current_end = None
        def flush():
            if current_type and current_start is not None and current_end is not None:
                value = text[current_start:current_end].strip()
                if value:
                    entities[current_type].append(value)
        for tag_id, (start, end) in zip(pred, offsets):
            if start == end:
                continue
            tag = ID2LABEL.get(int(tag_id), "O")
            if tag == "O":
                flush(); current_type = None; current_start = current_end = None
                continue
            prefix, typ = tag.split("-", 1)
            if prefix == "B" or current_type != typ:
                flush(); current_type = typ; current_start = start; current_end = end
            else:
                current_end = end
        flush()

        # The model predicts entity spans. This rule table only normalizes each predicted
        # span to the project's canonical label; it does not search the full sentence.
        def canonical(entity_type):
            values = entities[entity_type]
            if not values:
                return None
            field = {"DAMAGE": "damage_type", "PART": "vehicle_part", "SIDE": "side"}[entity_type]
            normalized = extract_claim_fields(values[0]).get(field)
            return normalized or values[0].strip().lower()

        return {
            "model_name": f"gbert_ner:{self.checkpoint}",
            "damage_type": canonical("DAMAGE"),
            "vehicle_part": canonical("PART"),
            "side": canonical("SIDE"),
            "entities": entities,
            "is_automated": True,
            "notes": ["GBERT predicts entity spans; project terminology rules normalize the predicted spans."],
        }
