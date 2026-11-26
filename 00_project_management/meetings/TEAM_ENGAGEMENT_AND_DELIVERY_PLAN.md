# Team Engagement & Delivery Plan

**Project:** Explainable Multimodal Deep Learning for Automated Car Insurance Claim Assessment  
**Version:** 1.0 | **Date:** 26 November 2026

## 1. Current status

**Completed by Tarun**
- Created the project folder structure and initial project files.
- Initialised the Git repository and committed the project structure.
- Connected the local repository to GitHub.
- Pushed the `main` and `develop` branches to GitHub.

**GitHub repository:** https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai

## 2. Team actions and project sequence

| Step | Action | Owner / participants | Status |
|---|---|---|---|
| 1 | Accept the GitHub repository invitation sent by Tarun. Sign in with the invited GitHub account and select **Accept invitation**. Share your GitHub username and confirm access in the team chat. | Every team member | To do |
| 2 | Clone the repository, switch to `develop`, pull the latest files, and review the project guidance. | Every team member | After Step 1 |
| 3 | Review and approve the data flow, model interfaces, shared environment, evaluation measures, and module acceptance rules. Record the decisions. | All four members | Milestone 3 |
| 4 | Start parallel module development after **Milestone 3 – Project Architecture Ready** is approved. | Sesha, Mohammad, Kavya; Tarun coordinates | Gated by Step 3 |
| 5 | Submit each module through a feature branch and pull request to `develop`. Review and test before merge. | Module owner + reviewer; Tarun coordinates merges | During development |
| 6 | Integrate the modules, complete end-to-end testing, final evaluation, demo, report, and presentation. | Tarun leads; all members contribute | Final phase |

## 3. Workstream ownership

| Owner | Main deliverables | Handover |
|---|---|---|
| **Sesha** | U-Net and DeepLabV3+ damage segmentation; segmentation comparison and explainability. | Working model, training/evaluation scripts, metrics, explainability outputs, tests and README. |
| **Mohammad** | Mask R-CNN damage detection/instance segmentation; EfficientNet-B0 damage severity classification; model evaluation and explainability. | Working models, training/evaluation scripts, metrics, explainability outputs, tests and README. |
| **Kavya** | German claim-text preparation; German BERT; image-text fusion using concatenation and cross-attention; text/fusion evaluation and explainability. | NLP and fusion modules, evaluation results, explainability outputs, tests and README. |
| **Tarun** | Project coordination and architecture; master dataset, data checks and approved splits; shared interfaces; model integration and final training runs; MLflow, ZenML, API/Streamlit, Docker and end-to-end evaluation. | Agreed architecture, integrated pipeline, tracked experiments, working application and final system results. |

**Shared responsibility:** All members contribute to architecture reviews, code reviews, testing and troubleshooting. The named owner is responsible for driving each workstream to completion.

## 4. GitHub working method

Each member must:
1. Accept the invitation and confirm repository access.
2. Clone the repository and work in their own local copy.
3. Create a feature branch from `develop` for each task.
4. Commit and push work to that feature branch.
5. Open a pull request to `develop`, describe the change and request a review.
6. Address review comments and confirm that tests pass before merge.

**Clone and prepare the project:**

```bash
git clone https://github.com/tarunmazumdertm-source/hfu-car-insurance-ai.git
cd hfu-car-insurance-ai
git switch develop
git pull origin develop
```

Do not push directly to `main` or `develop`. Do not upload raw datasets, large model files/checkpoints, passwords or API keys to GitHub. Use only approved dataset access and sharing methods.

## 5. Module handover standard

Every module must include:
- Source code and clear `train.py` / `evaluate.py` entry points where relevant.
- A configuration file and dependency notes.
- Tests using mock or approved sample data.
- Evaluation metrics and a short results summary.
- A README with setup and run instructions.

## 6. Meeting decisions

- Confirm that all members have accepted their GitHub invitations.
- Confirm the four workstream owners and shared review responsibility.
- Agree the architecture checklist and approve **Milestone 3 – Project Architecture Ready** before model implementation begins.
- Confirm the dataset access and sharing rules, development environment, and weekly progress check-in.

**Completion path:** Architecture approved → parallel module delivery → pull-request review → integration → system evaluation → final demo and submission.
