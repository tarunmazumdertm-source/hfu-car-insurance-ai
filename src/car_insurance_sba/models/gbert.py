LABELS = ["O", "B-DAMAGE", "I-DAMAGE", "B-PART", "I-PART", "B-SIDE", "I-SIDE"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def build_gbert_token_classifier(model_name_or_path: str = "deepset/gbert-base", local_files_only: bool = False):
    """Load the actual pretrained GBERT checkpoint for token classification."""
    from transformers import AutoModelForTokenClassification
    return AutoModelForTokenClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        local_files_only=local_files_only,
    )
