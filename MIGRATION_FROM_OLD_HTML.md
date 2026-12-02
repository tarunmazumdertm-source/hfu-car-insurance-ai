# Migration notes from the previous team HTML notebook

The former HTML export was reviewed before creating this modular package. Its synthetic proof of concept should not be confused with CarDD-trained results.

## What the earlier notebook showed

- A generated synthetic dataset, not CarDD.
- U-Net and DeepLabV3+ trained on synthetic generated images.
- Mask R-CNN only passed a one-batch smoke test; full training and COCO mAP evaluation were not complete.
- The custom Transformer was randomly initialised and was not the pretrained `deepset/gbert-base` model.
- EfficientNet severity results were very weak and the target labels were synthetic proxies.
- Cross-attention performed better than concatenation on the held-out synthetic set, but the result is not evidence of real-world claim matching.
- XAI faithfulness checks were poor and should not be presented as reliable explanations.
- Temperature scaling worsened the notebook's reported ECE and Brier score.
- The notebook's held-out wrong-acceptance rate exceeded its stated target. One example also showed a fusion `match` despite conflicting visual and text labels.

## Changes made in this replacement

1. CarDD COCO annotation reader rather than a synthetic image generator.
2. Real pretrained GBERT class and token-classification training script.
3. Full Mask R-CNN training entry point, with proper mAP evaluation still required before performance reporting.
4. Separate severity model definition requiring verified labels.
5. Fail-closed decision logic; automatic acceptance is disabled by default.
6. Dataset and annotation permission checks documented.
7. Local training and lightweight cloud demo dependencies separated.
8. Tests for schema, data conversion, routing and model tensor shapes.

## Important

No CarDD file has been downloaded in this package and no CarDD model has been trained. All new code must be run against the authorised release and tested on the user's Mac. Do not copy any old synthetic notebook metrics into the final project results table.
