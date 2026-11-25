# Team working agreement

## Operating model

Tarun is the integration lead and primary dataset/training owner. The other three members contribute code from their own laptops through GitHub. The team does not share one live working directory.

## Suggested workstream owners (confirm with the team)

- Computer vision: U-Net, DeepLabV3+ and Mask R-CNN modules
- NLP: German BERT preprocessing and inference interface
- Multimodal: feature interfaces, concatenation baseline and cross-attention fusion
- Integration/MLOps: experiment logging, pipeline integration, tests and application wiring

Workstream ownership does not prevent peer review or shared testing.

## Dataset access

Code contributors use synthetic fixtures and tests by default. Full dataset access is granted only when required, through the approved Drive folder and under the dataset permission terms.

## Integration cadence

- Keep feature branches small and task-focused.
- Merge reviewed pull requests into `develop`.
- Integrate `develop` into `main` only at agreed stable milestones.
- Record major technical choices in `00_project_management/`.
