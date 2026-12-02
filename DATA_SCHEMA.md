# Data and model interface schema

## Claim input (JSON)

```json
{
  "claim_id": "DEMO-0001",
  "image_path": "data/demo/car_damage.jpg",
  "description_de": "Die linke Tür meines Autos wurde zerkratzt.",
  "reported_damage_type": null,
  "reported_vehicle_part": null,
  "reported_side": null,
  "source": "user_upload"
}
```

`image_path` is local for training and optional in API/demo usage. The image may instead be supplied as an uploaded image object to the app.

## Visual model output

```json
{
  "model_name": "unet_cardd",
  "damage_detected": true,
  "damage_classes": ["scratch"],
  "predicted_mask_path": "outputs/masks/DEMO-0001.png",
  "confidence": null,
  "is_automated": true
}
```

Confidence is omitted/null until calibrated on a separate validation set. Do not interpret maximum softmax as calibrated confidence.

## Text extraction output

```json
{
  "model_name": "rule_baseline",
  "damage_type": "scratch",
  "vehicle_part": "door",
  "side": "left",
  "is_automated": false,
  "limitations": ["keyword baseline; not a trained GBERT result"]
}
```

## Fusion output

```json
{
  "model_name": "not_configured",
  "consistency": "unknown",
  "score": null,
  "is_automated": false
}
```

Allowed consistency values: `match`, `partial`, `mismatch`, `unknown`.

## Routing output

```json
{
  "route": "human_review",
  "auto_accept_enabled": false,
  "reasons": ["automated visual model unavailable", "fusion model unavailable"]
}
```

## Label rules

- CarDD visual category IDs are read from the annotation JSON category names and mapped by name, not assumed numeric IDs.
- German NER uses BIO tags: `O`, `B-DAMAGE`, `I-DAMAGE`, `B-PART`, `I-PART`, `B-SIDE`, `I-SIDE`.
- `small`, `medium`, `large` are not automatically expert repair-severity labels. Use only a verified severity annotation protocol.
