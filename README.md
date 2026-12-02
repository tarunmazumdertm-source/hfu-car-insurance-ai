# HFU Car Insurance AI — CarDD Project v2

**Project:** Explainable Multimodal Deep Learning for Automated Car Insurance Claim Assessment

**Purpose:** Research prototype linking vehicle-damage photographs to German claim descriptions.

This is a modular replacement for the earlier all-in-one synthetic notebook. It contains working software components, training entry points and tests. It does **not** contain the CarDD dataset or claim any trained performance on CarDD.

## Where to start

- Guided notebook: `notebooks/Car_Insurance_CarDD_Project.ipynb`
- Main user interface: `app.py`
- Full setup and training commands: this README
- CarDD permission email draft: `01_data_acquisition/CARDD_PERMISSION_REQUEST_TEMPLATE.md`
- Code/test verification limits: `BUILD_VERIFICATION.md`

## What is included

- CarDD COCO annotation inspector and dataset reader for local, permissioned data.
- Image-level manifest creation with exact-duplicate hash grouping.
- Multi-class U-Net and TorchVision DeepLabV3+ segmentation models and training script.
- TorchVision Mask R-CNN instance-segmentation model and training script.
- EfficientNet-B0 model definition for a separately verified severity label table.
- Pretrained German BERT token-classification model and fine-tuning script.
- Feature-concatenation and cross-attention fusion model definitions.
- A conservative claim-routing rule engine that defaults to human review.
- Streamlit demo that runs without CarDD or trained model weights.
- Unit tests and step-by-step data/deployment documentation.

## Read this before downloading or sharing CarDD

CarDD is **not included** and this project does not automatically download it. The official website requires the licensing form and prior consent. The licence says the dataset cannot be transferred or distributed to third parties without prior authorization. Get written approval that explicitly covers each person who will access the files, any shared Drive location, cloud processing, and any distribution of trained weights or derived material. Do not put CarDD images, annotations, screenshots, or checkpoints in GitHub or Streamlit Cloud unless the permission expressly allows it.

- Official dataset page: https://cardd-ustc.github.io/
- Licence: https://cardd-ustc.github.io/docs/CarDD_license.pdf
- Contact: wangxk0624@mail.ustc.edu.cn

## Local data is recommended for training

CarDD contains high-resolution images. For repeated epochs, local SSD storage is usually faster and more reliable than reading image files over a network. Download the dataset once after permission. Keep the original data outside GitHub. Set `CARDD_ROOT` to the local extracted dataset folder.

This project does **not** implement online streaming. The official download is gated by a licensing request. For repeated training epochs, a permissioned local copy is simpler and avoids repeated network transfers. The Streamlit Cloud demo receives an image uploaded by the viewer and does not access your Mac's local dataset.

## Hardware and software

Recommended local environment: Python 3.12, PyTorch and TorchVision with Apple MPS on an Apple Silicon Mac. Start with image size 384 and batch size 2–4. MPS supports many operations but not every operation. The project selects MPS automatically on Apple Silicon; if a specific operation fails on MPS, rerun with `CAR_INSURANCE_DEVICE=cpu` for a CPU run. Mask R-CNN and full multi-model training may need cloud NVIDIA GPU time. Streamlit Community Cloud is for app hosting, not model training.

## 1. Set up the environment on your Mac

From the repository root:

```bash
conda activate car_insurance_ai
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-training.txt
python -m pip install -e . --no-deps
```

Confirm PyTorch and MPS:

```bash
python - <<'PY'
import torch, torchvision
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('MPS built:', torch.backends.mps.is_built())
print('MPS available:', torch.backends.mps.is_available())
PY
```

If an operation is not supported on MPS, choose CPU explicitly for that run:

```bash
CAR_INSURANCE_DEVICE=cpu python scripts/train_segmentation.py --help
```

## 2. Obtain and inspect CarDD

1. Open the official CarDD website and download the licensing form.
2. Complete it and email it to the contact listed by the authors.
3. Wait for the permission and download instructions.
4. Check whether permission covers your own work, team access, shared storage, cloud inference, and model artefact sharing.
5. Extract the authorised copy locally. Do not change the original annotation files.

Set the root path in your terminal (change it to your actual extracted folder):

```bash
export CARDD_ROOT="$HOME/datasets/CarDD"
```

Inspect the extracted structure and find the COCO JSON file(s):

```bash
find "$CARDD_ROOT" -type f \( -name '*.json' -o -name '*.xlsx' -o -name '*.xls' \) | sort
python scripts/inspect_cardd.py --root "$CARDD_ROOT"
```

The script reports discovered JSON files, categories, image counts, annotation counts, missing image paths and the first few image records. It does not infer a folder name or silently download anything.

## 3. Create an image-level manifest

If the download includes one COCO annotation JSON (the script also writes a merged copy to `data/manifests/cardd_merged_annotations.json`):

```bash
python scripts/create_manifest.py \
  --annotations "$CARDD_ROOT/annotations/instances_default.json" \
  --images-dir "$CARDD_ROOT/images" \
  --output data/manifests/cardd_manifest.csv
```

Replace the annotation and image paths with the actual paths reported by the inspection script.

If the release includes separate official train/validation/test annotation JSON files, preserve those splits rather than creating new random splits:

```bash
python scripts/create_manifest.py \
  --train-json "$CARDD_ROOT/annotations/train.json" \
  --val-json "$CARDD_ROOT/annotations/val.json" \
  --test-json "$CARDD_ROOT/annotations/test.json" \
  --images-dir "$CARDD_ROOT/images" \
  --output data/manifests/cardd_manifest.csv \
  --merged-json data/manifests/cardd_merged_annotations.json
```

Use the actual filenames in your download. The generated random split requires at least five unique image groups. Exact duplicate images across different official splits cause the script to stop for manual review instead of silently leaking them across splits. Near duplicates still require a visual or perceptual-hash audit. Keep the source split if it is documented in your downloaded release and paper.

## 4. Train the first real segmentation baseline

Start with U-Net. This gives you a manageable first real-data task on the M1.

```bash
python scripts/train_segmentation.py \
  --annotations data/manifests/cardd_merged_annotations.json \
  --images-dir "$CARDD_ROOT/images" \
  --manifest data/manifests/cardd_manifest.csv \
  --architecture unet \
  --image-size 384 \
  --batch-size 2 \
  --epochs 20 \
  --output models/checkpoints/unet_cardd.pt
```

Run DeepLabV3+ only after the data pipeline and U-Net run correctly:

```bash
python scripts/train_segmentation.py \
  --annotations data/manifests/cardd_merged_annotations.json \
  --images-dir "$CARDD_ROOT/images" \
  --manifest data/manifests/cardd_manifest.csv \
  --architecture deeplabv3plus \
  --pretrained-backbone \
  --image-size 384 \
  --batch-size 2 \
  --epochs 20 \
  --output models/checkpoints/deeplabv3plus_cardd.pt
```

These are example commands. Use the actual paths, inspect training/validation behaviour and set the epoch count after a pilot run. The script saves the best checkpoint by validation Dice and prints held-out metrics only for the test split.

## 5. Prepare the other labels before training those models

### Mask R-CNN

The CarDD reader converts COCO polygon masks and bounding boxes into TorchVision's instance-target format. Train with:

```bash
python scripts/train_maskrcnn.py \
  --annotations data/manifests/cardd_merged_annotations.json \
  --images-dir "$CARDD_ROOT/images" \
  --manifest data/manifests/cardd_manifest.csv \
  --epochs 10 \
  --pretrained \
  --output models/checkpoints/maskrcnn_cardd.pt
```

A successful training loop is not a performance result. Run a proper held-out COCO mAP evaluation before reporting detection performance. Include `--pretrained` for COCO transfer learning; omit it if the weight download is unavailable or you need a scratch baseline. RLE annotations require `pycocotools`; polygon annotations are handled directly.

### EfficientNet-B0

The model definition is included. Before training, inspect the dataset's accompanying spreadsheet and documentation. Do not assume that object size is a real damage-severity label. Create a verified CSV with columns `image_path,label,split` where `label` is an expert-defined visual severity class and `split` is train, val or test. If the official metadata does not support this, annotate a small subset with a documented protocol or remove severity classification from the evaluated scope. Damage extent is not repair cost.

### German BERT

The proposal uses token classification. `seqeval` reports entity-level precision, recall and F1 rather than only token accuracy. The small synthetic generator creates example BIO-tagged data to check the code path. It is not enough for a credible generalisation claim; expand and independently review the corpus, and keep held-out writing styles unseen. Run: `python scripts/generate_synthetic_ner.py`. The generated files are at `data/synthetic/ner/`. The included 10 examples only test code flow; expand and independently review the corpus before making performance claims. A JSONL record uses word-level tokens and BIO tags, for example:

```json
{"tokens":["Die","linke","Tür","wurde","zerkratzt","."],"tags":["O","B-SIDE","B-PART","O","B-DAMAGE","O"]}
```

Create separate training, validation and test records. Keep sentence templates or paraphrase families out of the test set. Then run:

```bash
python scripts/train_gbert_ner.py \
  --train-jsonl data/synthetic/ner/train.jsonl \
  --validation-jsonl data/synthetic/ner/val.jsonl \
  --test-jsonl data/synthetic/ner/test.jsonl \
  --output models/checkpoints/gbert_claim_ner
```

The script downloads `deepset/gbert-base` from Hugging Face when required. For an offline run, download/cache the model first and use `--model-name-or-path` with the local cache path.

### Synthetic matched/mismatched image-text pairs

After creating the manifest and merged annotation JSON, generate carefully labelled synthetic pairs for a development experiment:

```bash
python scripts/generate_claim_pairs.py \
  --annotations data/manifests/cardd_merged_annotations.json \
  --manifest data/manifests/cardd_manifest.csv \
  --output-dir data/synthetic/claim_pairs
```

Train the fusion comparison:

```bash
python scripts/train_fusion.py \
  --train-jsonl data/synthetic/claim_pairs/train.jsonl \
  --validation-jsonl data/synthetic/claim_pairs/val.jsonl \
  --test-jsonl data/synthetic/claim_pairs/test.jsonl \
  --images-dir "$CARDD_ROOT/images" \
  --fusion cross_attention \
  --output models/checkpoints/fusion_cross_attention.pt
```

The generator creates synthetic damage-type descriptions only. It does not invent a vehicle part or side label. The data are synthetic and the results must be reported as a controlled proof of concept, not real German customer-claim performance.

### Generate GBERT NER annotation files

The pair generator also creates `ner_train.jsonl`, `ner_val.jsonl` and `ner_test.jsonl`. Inspect these files and the generated token tags before training. Only damage-type tags are generated; part and side tags require genuine annotations.

```bash
python scripts/train_gbert_ner.py \
  --train-jsonl data/synthetic/ner/train.jsonl \
  --validation-jsonl data/synthetic/ner/val.jsonl \
  --test-jsonl data/synthetic/ner/test.jsonl
```

## 6. Run the Streamlit prototype

The app works without model weights. It uses a clearly labelled text-rule baseline and asks the user to select a visual damage label manually. Manual visual labels are never treated as automated evidence; routing defaults to human review.

```bash
streamlit run app.py
```

To use trained segmentation, GBERT NER or fusion checkpoints locally:

```bash
export SEGMENTATION_CHECKPOINT="models/checkpoints/unet_cardd.pt"
export SEGMENTATION_ARCH="unet"
export GBERT_CHECKPOINT="models/checkpoints/gbert_claim_ner"
export FUSION_CHECKPOINT="models/checkpoints/fusion_cross_attention.pt"
export FUSION_CALIBRATION="models/checkpoints/fusion_temperature.json"
streamlit run app.py
```

The app can load local segmentation, GBERT NER and fusion checkpoints through `SEGMENTATION_CHECKPOINT`, `GBERT_CHECKPOINT` and `FUSION_CHECKPOINT`. The fusion raw softmax score is uncalibrated. Fit temperature scaling using validation data only with `scripts/calibrate_fusion.py`, inspect ECE and Brier before/after, then evaluate once on the untouched test split. Do not claim calibration improved unless the held-out evidence supports it. Automatic acceptance remains disabled by default and the app always routes to human review.

## 7. Calibration

After training a fusion model, fit a temperature on the validation split only:

```bash
python scripts/calibrate_fusion.py \
  --validation-jsonl data/synthetic/claim_pairs/val.jsonl \
  --images-dir "$CARDD_ROOT/images" \
  --checkpoint models/checkpoints/fusion_cross_attention.pt \
  --output models/checkpoints/fusion_temperature.json
```

This produces validation ECE and Brier scores before and after scaling. Do not use the test split to select the temperature or decision threshold. The file can be loaded by the local app through `FUSION_CALIBRATION`; do not label it representative real-world calibration when it was fitted on synthetic pairs. A calibrated score alone does not make an auto-accept policy safe.

## 8. Experiment tracking with MLflow

The segmentation training script logs parameters, epoch metrics and the selected checkpoint to local MLflow when MLflow is installed.

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` in your browser. The MLflow store and checkpoints remain local and are ignored by Git.

## 9. Test the project

```bash
python -m pytest -q
```

Run static compile checks:

```bash
python -m compileall -q src scripts app.py
```

## 10. Repository and deployment rules

- GitHub contains source code, configuration, tests and documentation only.
- Do not commit raw/processed CarDD, annotation JSON files, private claim data, model checkpoints, or credentials.
- Streamlit Community Cloud deploys the GitHub app code. It does not see your Mac's local dataset or checkpoints.
- For a safe cloud demo, use the app's manual visual label and rule-based text baseline. To deploy trained weights or use real CarDD images in the cloud, get explicit licence permission first and plan secure storage separately.
- Use the root `requirements.txt` for Streamlit Cloud. Use `requirements-training.txt` only on the local training machine.

For a local container demo, run `docker build -t hfu-car-insurance-demo .` and `docker run --rm -p 8501:8501 hfu-car-insurance-demo`. This image contains only the light app dependencies and no CarDD or checkpoints. See `DATA_LICENSE_AND_ACCESS.md`, `DATA_SCHEMA.md` and `STREAMLIT_DEPLOYMENT.md` before publishing.
