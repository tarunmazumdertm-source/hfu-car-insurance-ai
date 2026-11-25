# Contributing to the SBA project

## Team working model

- Tarun coordinates integration, maintains the authorised dataset and runs the main training jobs.
- Other members contribute source code, tests, documentation and small reproducible examples from their own computers.
- A full copy of the dataset is not required for normal code development.

## Branch naming

Use one task per branch, for example:

- `feature/unet-data-loader`
- `feature/german-bert-preprocessing`
- `feature/cross-attention-module`
- `feature/mask-rcnn-inference`
- `fix/image-resize-bug`
- `docs/model-interface`

## Basic workflow

```bash
git checkout develop
git pull origin develop
git checkout -b feature/short-task-name

# Make changes and run relevant tests
git status
git add src tests notebooks
git commit -m "Add short description of change"
git push -u origin feature/short-task-name
```

Open a pull request from the feature branch into `develop`. Do not push directly to `main` or `develop` unless the maintainer has explicitly asked you to do so.

## Code expectations

- Put reusable functions and classes under `src/`.
- Use notebooks for exploration and demonstrations, not as the only home of reusable code.
- Add tests under `tests/` for reusable logic.
- Do not hard-code local file paths, usernames or machine-specific settings.
- Read paths and parameters from configuration files or function arguments.
- Document expected input shapes, output shapes, data types and device behaviour.
- Make code work with a small synthetic fixture where possible.
- Do not assume an Apple MPS or NVIDIA CUDA device is available. Provide a CPU-safe test path.

## Data and security rules

- Never commit the full CarDD dataset or other large datasets.
- Never commit model weights, credentials, API keys, private claim data or personal information.
- Do not copy or share CarDD until the required permission and licence conditions have been confirmed.
- Do not use Google Drive as the active Git working directory. Use it for approved dataset storage and backups.

## Pull request checklist

- [ ] The change has one clear purpose.
- [ ] Tests or a small reproducible example are included.
- [ ] No dataset, model checkpoint, secret or personal data is included.
- [ ] No machine-specific absolute paths are hard-coded.
- [ ] The README or module documentation is updated when needed.
