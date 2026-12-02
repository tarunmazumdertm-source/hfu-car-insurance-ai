from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ..data.cardd import CarDDSemanticDataset, CLASS_NAMES
from ..device import get_device
from ..models.unet import UNet
from ..models.deeplab import build_deeplabv3plus
from ..tracking import mlflow_run


# Starting weights derived from the full training split's pixel distribution.
# Order follows CLASS_NAMES: background, dent, scratch, crack, glass, lamp, tire.
# Foreground weights use square-root median-frequency balancing; crack is capped
# conservatively to reduce instability from its very small pixel share.
DEFAULT_CLASS_WEIGHTS = (0.25, 0.88, 0.88, 3.00, 0.70, 1.19, 1.34)
LOSS_MODES = ("ce", "weighted_ce", "weighted_ce_dice")


def build_criterion(loss_mode, device, class_weights=None):
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {LOSS_MODES}; got {loss_mode!r}")
    if loss_mode == "ce":
        return nn.CrossEntropyLoss()
    weights = DEFAULT_CLASS_WEIGHTS if class_weights is None else tuple(class_weights)
    if len(weights) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} class weights in order {CLASS_NAMES}; got {len(weights)}"
        )
    if any((not torch.isfinite(torch.tensor(float(w)))) or float(w) <= 0 for w in weights):
        raise ValueError("Class weights must all be finite and greater than zero")
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight_tensor)


def multiclass_soft_dice_loss(logits, target, include_background=False, eps=1e-6):
    """Soft Dice loss across foreground classes; absent-class predictions are penalised."""
    if logits.ndim != 4 or target.ndim != 3:
        raise ValueError("Expected logits [B,C,H,W] and target [B,H,W]")
    num_classes = logits.shape[1]
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).to(probabilities.dtype)
    start_class = 0 if include_background else 1
    probabilities = probabilities[:, start_class:]
    one_hot = one_hot[:, start_class:]
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def segmentation_loss(logits, target, criterion, loss_mode):
    ce_loss = criterion(logits, target)
    if loss_mode == "weighted_ce_dice":
        return ce_loss + 0.5 * multiclass_soft_dice_loss(logits, target)
    return ce_loss


def multiclass_metrics(pred, target, num_classes=len(CLASS_NAMES)):
    """Macro Dice/IoU across classes present in prediction or target for a batch."""
    dices, ious = [], []
    for cls in range(1, num_classes):
        p = pred == cls
        t = target == cls
        intersection = (p & t).sum().item()
        pred_count = p.sum().item()
        target_count = t.sum().item()
        union = pred_count + target_count - intersection
        if pred_count == 0 and target_count == 0:
            continue
        dices.append((2 * intersection + 1e-7) / (pred_count + target_count + 1e-7))
        ious.append((intersection + 1e-7) / (union + 1e-7))
    return {
        "dice_macro_present": sum(dices) / len(dices) if dices else 0.0,
        "iou_macro_present": sum(ious) / len(ious) if ious else 0.0,
    }


def train_segmentation(
    annotations,
    images_dir,
    manifest,
    architecture="unet",
    image_size=384,
    batch_size=2,
    epochs=20,
    lr=3e-4,
    output="models/checkpoints/model.pt",
    num_workers=0,
    pretrained_backbone=False,
    evaluate_test=False,
    loss_mode="ce",
    class_weights=None,
):
    """Train on the train split and select checkpoints on validation.

    The held-out test split is not loaded or evaluated unless evaluate_test=True.
    Use that option only for the final, one-time evaluation after model choices
    have been frozen.
    """
    import pandas as pd

    df = pd.read_csv(manifest)
    required = {"image_id", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")
    train_ids = df.loc[df.split == "train", "image_id"].astype(int).tolist()
    val_ids = df.loc[df.split == "val", "image_id"].astype(int).tolist()
    if not train_ids or not val_ids:
        raise ValueError("Manifest must contain non-empty train and val splits")

    test_ids = df.loc[df.split == "test", "image_id"].astype(int).tolist()
    if evaluate_test and not test_ids:
        raise ValueError("Test evaluation requested, but the manifest has no test split")

    train_data = CarDDSemanticDataset(images_dir, annotations, train_ids, image_size, augment=True)
    val_data = CarDDSemanticDataset(images_dir, annotations, val_ids, image_size, augment=False)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = None
    if evaluate_test:
        test_data = CarDDSemanticDataset(images_dir, annotations, test_ids, image_size, augment=False)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = get_device()
    if architecture == "unet":
        model = UNet(num_classes=len(CLASS_NAMES))
    elif architecture == "deeplabv3plus":
        model = build_deeplabv3plus(num_classes=len(CLASS_NAMES), pretrained_backbone=pretrained_backbone)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = build_criterion(loss_mode, device, class_weights)
    saved_class_weights = None if loss_mode == "ce" else list(
        DEFAULT_CLASS_WEIGHTS if class_weights is None else class_weights
    )
    use_imagenet_norm = architecture == "deeplabv3plus" and pretrained_backbone
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    best_dice = -1.0
    best_val_metrics = {}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(loader):
        model.eval()
        total_loss = 0.0
        intersections = torch.zeros(len(CLASS_NAMES), dtype=torch.float64)
        pred_counts = torch.zeros(len(CLASS_NAMES), dtype=torch.float64)
        target_counts = torch.zeros(len(CLASS_NAMES), dtype=torch.float64)
        with torch.no_grad():
            for images, masks in loader:
                images, masks = images.to(device), masks.to(device)
                if use_imagenet_norm:
                    images = (images - mean) / std
                logits = model(images)
                if isinstance(logits, dict):
                    logits = logits["out"]
                total_loss += segmentation_loss(logits, masks, criterion, loss_mode).item()
                predictions = logits.argmax(1)
                for cls in range(1, len(CLASS_NAMES)):
                    p_mask = predictions == cls
                    t_mask = masks == cls
                    intersections[cls] += (p_mask & t_mask).sum().cpu().double()
                    pred_counts[cls] += p_mask.sum().cpu().double()
                    target_counts[cls] += t_mask.sum().cpu().double()
        valid = (pred_counts + target_counts) > 0
        dice = (2 * intersections + 1e-7) / (pred_counts + target_counts + 1e-7)
        union = pred_counts + target_counts - intersections
        iou = (intersections + 1e-7) / (union + 1e-7)
        metrics = {
            "dice_macro_present": float(dice[valid].mean()) if valid.any() else 0.0,
            "iou_macro_present": float(iou[valid].mean()) if valid.any() else 0.0,
        }
        return total_loss / max(len(loader), 1), metrics

    with mlflow_run(
        "HFU-CarDD-Segmentation",
        run_name=f"{architecture}-{loss_mode}",
        params={
            "architecture": architecture,
            "image_size": image_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "pretrained_backbone": pretrained_backbone,
            "device": str(device),
            "evaluate_test": bool(evaluate_test),
            "loss_mode": loss_mode,
            "class_weights": saved_class_weights,
        },
    ) as mlflow:
        for epoch in range(1, epochs + 1):
            model.train()
            running = 0.0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                if use_imagenet_norm:
                    images = (images - mean) / std
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                if isinstance(logits, dict):
                    logits = logits["out"]
                loss = segmentation_loss(logits, masks, criterion, loss_mode)
                loss.backward()
                optimizer.step()
                running += loss.item()
            train_loss = running / max(len(train_loader), 1)
            val_loss, val_metrics = evaluate(val_loader)
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"val_dice={val_metrics['dice_macro_present']:.4f} "
                f"val_iou={val_metrics['iou_macro_present']:.4f}"
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_dice": val_metrics["dice_macro_present"],
                        "val_iou": val_metrics["iou_macro_present"],
                    },
                    step=epoch,
                )
            if val_metrics["dice_macro_present"] > best_dice:
                best_dice = val_metrics["dice_macro_present"]
                best_val_metrics = dict(val_metrics)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "architecture": architecture,
                        "class_names": CLASS_NAMES,
                        "image_size": image_size,
                        "imagenet_normalized": use_imagenet_norm,
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "loss_mode": loss_mode,
                        "class_weights": saved_class_weights,
                    },
                    output,
                )
        if mlflow is not None and output.exists():
            mlflow.log_artifact(str(output))

    if not output.exists():
        raise RuntimeError(f"Training finished without writing a checkpoint: {output}")

    print("Best validation metrics:", best_val_metrics)
    print("Saved checkpoint:", output)

    if evaluate_test:
        checkpoint = torch.load(output, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_loss, test_metrics = evaluate(test_loader)
        print("TEST (held-out; explicit final evaluation):", {"loss": test_loss, **test_metrics})
        return {"test_loss": test_loss, **test_metrics}

    print("Held-out test evaluation skipped. Use --evaluate-test only for the final one-time evaluation.")
    return {"best_val_dice": best_dice, **best_val_metrics, "checkpoint": str(output)}
