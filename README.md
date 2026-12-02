# HFU University Project: Explainable Multimodal AI for Car Insurance Claim Assessment

**Project type:** University deep learning project  
**Project status:** Version 1 — project foundation and first technical prototype  
**Milestone date:** 2 December 2026

> **Live application:** [https://hfu-car-insurance-ai.streamlit.app/](https://hfu-car-insurance-ai.streamlit.app/)  
> **GitHub repository:** [https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai](https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai)

---

## 1. Project overview

The project aims to develop an **explainable multimodal AI prototype that supports the preliminary assessment of vehicle damage for motor insurance claims**.

The prototype combines two types of evidence:

1. **Vehicle photographs** showing visible damage.
2. **German accident or claim descriptions** supplied as text.

The computer vision part is intended to identify and locate visible vehicle damage. The natural language processing (NLP) part is intended to extract structured information from German claim descriptions. A multimodal component will compare the visual evidence with the text evidence and provide an understandable assessment summary.

The intended result is a decision-support prototype that can help a human reviewer organise claim information, see where the evidence agrees or differs, and identify cases that need further review.

### Project objectives

- Detect and segment visible vehicle damage in photographs.
- Identify damage categories such as dent, scratch, crack, glass shatter, lamp broken and tire flat.
- Explore visual damage-severity classification. Severity labels are research categories and are **not repair-cost estimates**.
- Extract relevant details from German claim descriptions, such as damage type, vehicle part and side, where those details are present.
- Compare image evidence with the information extracted from the claim description.
- Explore feature-concatenation and cross-attention approaches for multimodal fusion.
- Provide explainability outputs, such as image-region and text-token attributions, to support human understanding.
- Demonstrate a simple end-to-end workflow in a browser-based application.

### Intended users and use

The intended user is a claims reviewer or an academic demonstrator. The prototype is for research and learning. It is not an operational insurance system and does not make binding insurance decisions.

### Scope and limitations

The project does **not** make real decisions about policy coverage, liability, fraud, claim acceptance or rejection, repair cost, or payment. Any routing or business rules in the demonstration are simulated. Uncertain, incomplete or mismatched evidence should be presented for human review rather than treated as an automatic decision.

---

## 2. Live demo and source code

| Resource | Link | Purpose |
|---|---|---|
| **Live Streamlit application** | [Open the demo](https://hfu-car-insurance-ai.streamlit.app/) | Browser-based demonstration of the current prototype. |
| **GitHub repository** | [Open the repository](https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai) | Source code, documentation, tests and project history. |
| **Project documentation** | [`12_documentation/`](12_documentation/) | Architecture and technical notes. |
| **Data and licence notes** | [`DATA_LICENSE_AND_ACCESS.md`](DATA_LICENSE_AND_ACCESS.md) | Dataset access and handling guidance. |

The Streamlit application is a demonstration interface. A live interface does not mean that every proposed model has been trained, integrated and validated. Please see the implementation status in Section 6.

---

## 3. End-to-end project workflow

The intended system follows this workflow:

```mermaid
flowchart TD
    A[Vehicle photograph] --> B[Image quality checks]
    B --> C[Computer vision models]
    C --> D[Damage regions and visual categories]
    E[German claim description] --> F[Text preprocessing]
    F --> G[German BERT information extraction]
    D --> H[Multimodal evidence comparison]
    G --> H
    H --> I[Explainable assessment summary]
    I --> J[Simulated decision-support routing]
    J --> K[Human review where needed]
```

### Main technical components

| Component | Planned approach | Purpose |
|---|---|---|
| Image quality | Image-quality checks | Identify images that may be too blurred, dark or unsuitable for analysis. |
| Damage segmentation | U-Net and DeepLabV3+ | Locate damage regions at pixel level. |
| Instance detection and segmentation | Mask R-CNN | Detect separate damage instances and their regions. |
| Visual severity | EfficientNet-B0 | Explore damage-size/severity labels; not repair-cost prediction. |
| German NLP | German BERT (`deepset/gbert-base`) | Extract structured information from German claim descriptions. |
| Multimodal fusion | Feature concatenation and cross-attention | Compare and combine information from the image and text pathways. |
| Explainability | Grad-CAM-style image attribution and text occlusion/attribution | Show which image regions or text tokens influence a model output. |
| Decision support | Simulated rules and confidence-aware routing | Present a review recommendation; not an automated insurance decision. |
| Application | Streamlit | Provide a simple browser-based demonstration. |

---

## 4. Dataset and data preparation

### CarDD dataset

The computer vision work uses the **Car Damage Detection (CarDD)** dataset in COCO format. The local dataset inspected for Version 1 contains:

| Split | Images | Annotations |
|---|---:|---:|
| Training | 2,816 | 6,211 |
| Validation | 810 | 1,744 |
| Test | 374 | 785 |
| **Total** | **4,000** | **8,740** |

The six damage categories are:

- Dent
- Scratch
- Crack
- Glass shatter
- Lamp broken
- Tire flat

The original train, validation and test splits are preserved. The manifest checks found no exact duplicate images across the three splits and no unresolved image paths in the inspected COCO annotations. Near-duplicate review is a separate task and is not claimed to be complete.

### German claim descriptions

CarDD provides vehicle images and visual damage annotations; it does not provide the German insurance narratives or policy records required for the proposed NLP and multimodal work. German claim descriptions and matched/mismatched image-text examples are therefore planned as **synthetic research examples**. They must be identified as synthetic and must not be presented as real customer claims.

### Data handling

CarDD is not included in this repository. Users must obtain the dataset directly from its official source and comply with the applicable licence and permission terms. Do not upload CarDD images, annotations, derived files, screenshots or trained weights to GitHub, Streamlit Cloud or another shared service unless the relevant written permission expressly allows that use.

- Official dataset page: [https://cardd-ustc.github.io/](https://cardd-ustc.github.io/)
- Dataset licence: [https://cardd-ustc.github.io/docs/CarDD_license.pdf](https://cardd-ustc.github.io/docs/CarDD_license.pdf)

The repository `.gitignore` excludes local raw data, manifests, generated annotations and model checkpoints. Keep these files local unless their distribution is specifically permitted.

---

## 5. Team responsibility matrix

The following matrix records the agreed working division for the four-person team. Model owners are responsible for developing and reporting their workstream. Integration, cross-workstream testing and the final demonstration are collaborative activities.

| Workstream | Tarun | Sesha | Mohammad | Kavya | Main deliverable |
|---|---|---|---|---|---|
| Project coordination and system architecture | **Lead / Integrate** | Consult | Consult | Consult | Scope, architecture, milestones and integration plan |
| Dataset access, data governance and shared data pipeline | **Lead** | Support / review | Support / review | Support / review | Dataset register, COCO reader, manifests and data-quality checks |
| U-Net and DeepLabV3+ segmentation | Integrate | **Lead** | Consult | Consult | Segmentation models, training and evaluation results |
| Segmentation explainability | Integrate | **Lead** | Consult | Consult | Image-region explanations and segmentation analysis |
| Mask R-CNN instance detection/segmentation | Integrate | Consult | **Lead** | Consult | Damage-instance detections and masks |
| EfficientNet-B0 visual severity | Integrate | Consult | **Lead** | Consult | Severity-classification experiments and evaluation |
| German text preprocessing and GBERT | Integrate | Consult | Consult | **Lead** | German text pipeline and structured claim information |
| Image-text feature concatenation and cross-attention | **System integration** | Consult | Consult | **Lead** | Multimodal fusion experiments and comparison |
| Decision-support workflow and Streamlit application | **Lead** | Support / test | Support / test | Support / test | Demonstration workflow, evidence comparison and review routing |
| MLOps, experiment tracking and repository integration | **Lead** | Record model runs | Record model runs | Record model runs | Reproducible experiments, Git workflow and integrated code |
| Final evaluation, documentation and presentation | **Coordinate** | Report segmentation results | Report detection/severity results | Report NLP/fusion results | Combined evaluation, limitations and final presentation |

**Team working principle:** Each workstream owner develops and documents the assigned component. The team reviews interfaces, tests integration and contributes to the final evaluation. The matrix describes responsibility allocation; it does not imply that every model has already been trained or completed.

---

## 6. Version 1 milestone — 2 December 2026

Version 1 establishes the project's shared codebase, data-preparation foundation, initial segmentation experiments and demonstration application.

### Completed in this milestone

- Established the modular Python project structure and source package.
- Added model definitions, training entry points and supporting scripts for the planned computer vision, NLP, fusion and decision-support components.
- Inspected the local CarDD COCO dataset: 4,000 images and 8,740 annotations across the original splits.
- Created and validated dataset manifests while preserving the original train/validation/test separation.
- Implemented and tested the CarDD semantic data loader and aspect-ratio-preserving image/mask preparation.
- Verified a U-Net forward/backward training step using Apple MPS on an Apple M1 Mac.
- Ran initial U-Net pilot experiments on real CarDD images.
- Added automated tests for data loading, model components, pipeline behaviour, calibration and loss functions.
- Added the Streamlit application and project setup/deployment documentation.
- Committed Version 1 to Git and integrated commit `b1c4e5f` into the shared `develop` branch.

### Verification results

| Check | Version 1 result |
|---|---|
| CarDD image files referenced by the inspected COCO splits | No unresolved paths |
| Original split counts | 2,816 train / 810 validation / 374 test |
| Total COCO annotations | 8,740 |
| Python compilation | Passed |
| Automated unit tests | **21 passed** |
| Apple MPS basic U-Net training step | Passed |
| U-Net class-weighted pilot | Completed; still experimental |

### Initial U-Net pilot result and limitation

A small class-weighted U-Net experiment used 128 training images and 96 validation images for five epochs at 256 × 256 resolution. The best validation result recorded was:

| Metric | Result |
|---|---:|
| Validation Dice | 0.0194 |
| Validation IoU | 0.0103 |

The diagnostic showed that the model predicted very little damage and struggled to learn most damage categories. This is a **low-performing experimental baseline**, not a successful damage-assessment model. The result is recorded transparently so that Version 2 can focus on the data pipeline, mask handling, loss behaviour, training strategy and validation methodology.

The test split has not been used for model selection or repeated tuning. Final test evaluation should happen only after the model and training approach are fixed.

---

## 7. Total project plan

The project will progress through the following stages. Version 1 establishes the foundation; the remaining stages complete and validate the full multimodal prototype.

| Phase | Main activities | Expected output | Status at Version 1 |
|---|---|---|---|
| 1. Project definition and architecture | Define use case, scope, system architecture, team roles and evaluation questions | Approved project scope and architecture | Foundation established |
| 2. Dataset and governance | Obtain permission, inspect CarDD, document sources and access limits | Dataset register and compliant local dataset access | Local dataset inspected; handling documented |
| 3. Data preparation | COCO reader, quality checks, masks, manifests, split integrity and preprocessing | Reusable image/mask data pipeline | Implemented and tested |
| 4. Computer vision | Train and compare U-Net, DeepLabV3+ and Mask R-CNN; develop EfficientNet-B0 severity experiments | Validated visual damage models | Components available; U-Net pilot is low-performing; remaining experiments continue |
| 5. German NLP | Prepare synthetic German descriptions, define labels and train/evaluate GBERT extraction | Structured claim-text extraction | Code components and scripts prepared; model validation remains |
| 6. Multimodal fusion | Build image/text interfaces; compare concatenation with cross-attention | Image-text evidence comparison | Model components prepared; end-to-end validation remains |
| 7. Explainability and calibration | Image attribution, text attribution, calibration and explanation checks | Interpretable model outputs with measured limits | Utilities prepared; full model-level evaluation remains |
| 8. Decision-support workflow | Combine image quality, visual/text match, confidence and simulated rules | Human-review-oriented assessment summary | Prototype logic prepared; integration and evaluation remain |
| 9. Application and deployment | Integrate components into Streamlit and prepare accessible demonstration | Browser-based prototype | Streamlit demo available; model integration continues |
| 10. Final evaluation and handover | Freeze model choices, evaluate once on the held-out test split, document findings and prepare presentation | Final report, reproducible code and demonstration | Planned |

### Proposed focused development sprint

A 30-day focused development sprint was proposed for **15 December 2026 to 15 January 2027**. The intended focus is to complete the data/model baseline, improve and compare visual models, build the text and fusion proof of concept, integrate the application and prepare evaluation evidence. The detailed sequence can be adjusted to the university's submission and supervision schedule.

---

## 8. Repository structure

```text
hfu-car-insurance-ai/
├── 00_project_management/       # Planning and team coordination
├── 01_data_acquisition/         # Data sources and permission documentation
├── 02_data_dictionary_quality/  # Data definitions and quality material
├── 03_data_preparation/         # Preparation workstream documentation
├── 04_exploratory_analysis/     # Exploratory analysis material
├── 05_model_development/        # Model development documentation
├── 06_model_evaluation/         # Evaluation documentation
├── 07_xai_explainability/       # Explainability documentation
├── 08_decision_engine/          # Decision-support documentation
├── 09_mlops/                    # Experiment and MLOps documentation
├── 10_application/              # Application documentation
├── 11_deployment/               # Deployment material
├── 12_documentation/            # Architecture and technical documents
├── configs/                     # Project configuration
├── notebooks/                   # Guided project notebook
├── scripts/                     # Inspection, preparation and training scripts
├── src/car_insurance_sba/       # Reusable Python package
├── tests/                       # Automated tests
├── data/                        # Local data folders; contents are ignored by Git
└── models/                      # Local checkpoints; weights are ignored by Git
```

---

## 9. Local setup

### Requirements

- Python 3.12
- Conda or another Python environment manager
- For model training: PyTorch and the packages listed in `requirements-training.txt`
- For the lightweight Streamlit demo: the packages listed in `requirements.txt`

### Create the environment

```bash
conda create -n car_insurance_ai python=3.12 -y
conda activate car_insurance_ai
python -m pip install --upgrade pip
```

### Install training and development dependencies

```bash
python -m pip install -r requirements-training.txt
python -m pip install -e . --no-deps
```

### Run the tests

```bash
python -m compileall -q src scripts app.py
python -m pytest -q
```

### Run the Streamlit application locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The hosted application is available at [hfu-car-insurance-ai.streamlit.app](https://hfu-car-insurance-ai.streamlit.app/).

### Use the local CarDD dataset for model work

Obtain CarDD separately and extract it to a local folder. Do not commit the dataset to Git. For the folder layout used during Version 1:

```bash
export CARDD_ROOT="$PWD/data/raw/cardd/CarDD_COCO"
python scripts/inspect_cardd.py --root "$CARDD_ROOT"
```

Training scripts require local dataset paths and a prepared manifest. See the script help and the data documentation before running training. Use the original train and validation splits during development. Do not use the test split until final model selection is complete.

---

## 10. Reproducibility and version control

- Work on feature branches and merge reviewed work into `develop`.
- Use `main` for the integrated version intended for general access and demonstration.
- Keep raw datasets, generated manifests, annotations and trained weights outside Git unless their distribution is explicitly permitted.
- Record training settings, random seeds, model checkpoints and evaluation metrics locally or in an approved experiment-tracking location.
- Keep synthetic claim descriptions clearly identified as synthetic.
- Report negative or low-performing model results as well as improvements.

---

## 11. Expected final deliverables

1. Documented and reproducible CarDD image/mask data pipeline.
2. Trained and evaluated visual damage models with per-class segmentation/detection metrics.
3. German claim-text extraction pipeline and evaluation results.
4. Multimodal image-text comparison using baseline concatenation and cross-attention approaches.
5. Explainability results for image and text evidence.
6. A simulated, human-review-oriented decision-support workflow.
7. Streamlit application for the end-to-end demonstration.
8. Technical documentation, experiment records, final report and presentation.

---

## 12. Disclaimer

This is a university research prototype. It is intended for academic experimentation and demonstration only. It is not validated for real insurance operations and must not be used to approve or reject claims, determine coverage or liability, detect fraud, estimate repair costs, or make decisions affecting customers. Any simulated rules and recommendations are for demonstration and must remain subject to human review.

---

## Contact and project links

- **Live demo:** [https://hfu-car-insurance-ai.streamlit.app/](https://hfu-car-insurance-ai.streamlit.app/)
- **GitHub:** [https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai](https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai)
