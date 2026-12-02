# Model interface contracts

These interfaces should be agreed before separate team modules are integrated.

## Common claim input

- `claim_id`: string
- `image_path` or uploaded PIL image
- `description_de`: original German text
- optional reported fields, if supplied by claimant

## Visual segmentation

Input: RGB tensor `[B, 3, H, W]`, float32 in `[0,1]` for current from-scratch segmentation models.

Output: logits `[B, 7, H, W]`, class 0 background and class 1–6 the six CarDD damage classes.

## Instance segmentation

Input: list of RGB image tensors, each `[3,H,W]`.

Target during training: `boxes [N,4]`, `labels [N]`, `masks [N,H,W]`, `image_id`, `area`, `iscrowd`.

Output: per-image boxes, labels, masks and scores.

## German BERT token classification

Input: token IDs `[B,L]`, attention mask `[B,L]`.

Output: token logits `[B,L,7]` for BIO labels `O`, `B-DAMAGE`, `I-DAMAGE`, `B-PART`, `I-PART`, `B-SIDE`, `I-SIDE`.

## Multimodal fusion

Image encoder output: image tokens `[B,N,D_img]`.

Text encoder output: text tokens `[B,L,D_text]`.

Fusion classifier output: logits `[B,3]` for `match`, `mismatch`, `partial`.

## Decision engine

Inputs: image quality result, automated visual result, text extraction result, fusion consistency, calibrated confidence, explicit threshold, and simulated-rule result. Automatic acceptance remains disabled in the Streamlit demo. Unknown or missing signals must lead to human review.

## Taxonomy boundary

CarDD's image annotations define damage categories. They do not automatically provide vehicle-part/side labels for each image. Do not use a text-generated vehicle part as visual ground truth. Visual severity and repair cost are separate fields and require separate evidence.
