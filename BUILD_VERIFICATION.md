# Build verification record

Build: CarDD project v2

Date: 2026-12-02

## Checks completed in the build environment

- Python source compilation: passed (`python -m compileall -q src scripts app.py`).
- Unit tests: 14 passed (`PYTHONPATH=src python -m pytest -q`).
- U-Net forward-shape test: included in unit tests.
- Feature-concatenation and cross-attention output-shape tests: included in unit tests.
- COCO reader and manifest duplicate-grouping tests: included in unit tests.
- Decision engine default fail-closed behaviour: included in unit tests.
- Temperature-scaling utility: included in unit tests.
- Pipeline confidence propagation and human-review default: included in unit tests.

## Checks not claimed

- No CarDD dataset was downloaded or processed in this build because dataset permission must be obtained first.
- No model was trained or evaluated on CarDD.
- No real insurance claims were used.
- No real-world claim approval performance is claimed.
- The Streamlit UI was checked structurally with a stub, not launched in a real browser or deployed to Community Cloud in this build environment.
- MPS was verified on the user's Mac in a prior step with PyTorch 2.15.0 and TorchVision 0.29.2; the complete training suite has not yet been run on that Mac.

## Important interpretation

Passing unit tests validates tested software behaviour. It does not establish model accuracy, data quality, calibration quality, explanation reliability, or production readiness.
