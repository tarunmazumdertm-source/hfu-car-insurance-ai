# Explainable Multimodal Deep Learning for Automated Car Insurance Claim Assessment

## Project purpose

This academic prototype studies how vehicle-damage photographs and German customer descriptions can be analysed together. It combines damage segmentation, visual severity classification, German text understanding, image-text consistency assessment, explainability and a confidence-based routing prototype.

## Project boundary

This is a research prototype, not a real insurance approval system. Policy eligibility will be simulated. A photograph alone cannot establish coverage, liability or whether a claim is genuine. Uncertain or unsupported cases should be routed to human review.

## Proposed model components

- U-Net: damage segmentation
- DeepLabV3+: comparative damage segmentation
- EfficientNet-B0: visual damage-severity classification
- German BERT: German claim-description understanding
- Cross-attention fusion: image-text consistency assessment
- Mask R-CNN: damage-instance detection and segmentation

## Collaboration model

Tarun maintains the primary project copy, manages the authorised dataset and coordinates the main training and integration. The other three members develop code on their own computers and contribute through GitHub branches and pull requests. They can use small synthetic fixtures and tests without downloading the full dataset.

## Data policy

- Do not commit raw, interim or processed datasets to GitHub.
- Do not commit model checkpoints, secrets, access tokens or private claim information.
- Keep the authorised dataset in the approved shared Google Drive location and on Tarun's local SSD for training.
- Share/download the dataset only in line with the dataset licence and permission terms.
- Use synthetic or small non-sensitive test fixtures for code tests.

## Development workflow

1. Pull the latest `develop` branch.
2. Create a feature branch for one task.
3. Implement reusable code under `src/`; use notebooks for exploration.
4. Add or update tests.
5. Push the branch and open a pull request into `develop`.
6. Obtain review before merging.

See `CONTRIBUTING.md` for the working rules.
