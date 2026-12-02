import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

CLASS_NAMES = ["background", "dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"]
ALIASES = {
    "dent": "dent", "scratch": "scratch", "crack": "crack",
    "glass shatter": "glass_shatter", "glass_shatter": "glass_shatter", "glass-shatter": "glass_shatter",
    "lamp broken": "lamp_broken", "lamp_broken": "lamp_broken", "lamp-broken": "lamp_broken",
    "tire flat": "tire_flat", "tire_flat": "tire_flat", "tire-flat": "tire_flat",
}


def normalize_category(name: str) -> str:
    return ALIASES.get(str(name).strip().lower(), str(name).strip().lower().replace(" ", "_"))


def read_coco(annotation_json: str | Path) -> dict[str, Any]:
    path = Path(annotation_json)
    if not path.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in data:
            raise ValueError(f"COCO JSON missing required key: {key}")
    return data


def category_id_to_label(data: dict) -> dict[int, int]:
    name_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    result = {}
    unknown = []
    for category in data["categories"]:
        name = normalize_category(category.get("name", ""))
        if name not in name_to_index or name == "background":
            unknown.append(name)
        else:
            result[int(category["id"])] = name_to_index[name]
    if unknown:
        raise ValueError(f"Unknown/unmapped CarDD categories: {unknown}. Inspect categories in the annotation JSON.")
    if not result:
        raise ValueError("No supported CarDD damage categories found in COCO JSON.")
    return result


def resolve_image_path(images_dir: str | Path, file_name: str) -> Path:
    root = Path(images_dir)
    direct = root / file_name
    if direct.exists():
        return direct
    basename_matches = list(root.rglob(Path(file_name).name)) if root.exists() else []
    if len(basename_matches) == 1:
        return basename_matches[0]
    if len(basename_matches) > 1:
        raise ValueError(f"Ambiguous image basename {file_name}; pass the correct image root/layout.")
    return direct



def _letterbox_pil(image: Image.Image, image_size: int, is_mask: bool = False):
    """Resize without changing aspect ratio, then pad to a square canvas.

    Returns the padded image, actual x/y scales, and left/top padding.
    Masks use nearest-neighbour interpolation and a background value of 0.
    """
    original_w, original_h = image.size
    if original_w <= 0 or original_h <= 0:
        raise ValueError(f"Invalid image size: {image.size}")

    scale = min(image_size / original_w, image_size / original_h)
    resized_w = max(1, int(round(original_w * scale)))
    resized_h = max(1, int(round(original_h * scale)))

    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    resized = image.resize((resized_w, resized_h), resample=resample)

    left = (image_size - resized_w) // 2
    top = (image_size - resized_h) // 2
    fill = 0 if image.mode == "L" else (0, 0, 0)
    canvas = Image.new(image.mode, (image_size, image_size), fill)
    canvas.paste(resized, (left, top))

    scale_x = resized_w / original_w
    scale_y = resized_h / original_h
    return canvas, scale_x, scale_y, left, top

def _draw_annotation(mask: Image.Image, ann: dict, class_value: int) -> None:
    draw = ImageDraw.Draw(mask)
    segmentation = ann.get("segmentation")
    if isinstance(segmentation, list):
        drawn = False
        for polygon in segmentation:
            if len(polygon) >= 6:
                points = [(float(polygon[i]), float(polygon[i + 1])) for i in range(0, len(polygon) - 1, 2)]
                draw.polygon(points, fill=int(class_value))
                drawn = True
        if not drawn:
            bbox = ann.get("bbox")
            if bbox and len(bbox) == 4:
                x, y, w, h = bbox
                draw.rectangle((x, y, x + w, y + h), outline=int(class_value), fill=int(class_value))
    elif isinstance(segmentation, dict):
        try:
            from pycocotools import mask as mask_utils
            decoded = mask_utils.decode(segmentation)
            if decoded.ndim == 3:
                decoded = decoded[:, :, 0]
            overlay = Image.fromarray((decoded > 0).astype("uint8") * int(class_value), mode="L")
            mask.paste(overlay, (0, 0), Image.fromarray((decoded > 0).astype("uint8") * 255, mode="L"))
        except ImportError as exc:
            raise RuntimeError("RLE segmentation requires pycocotools. Install requirements-training.txt.") from exc
    else:
        bbox = ann.get("bbox")
        if bbox and len(bbox) == 4:
            x, y, w, h = bbox
            draw.rectangle((x, y, x + w, y + h), outline=int(class_value), fill=int(class_value))


class CarDDSemanticDataset(Dataset):
    """COCO polygon/RLE annotation reader for multi-class semantic masks."""
    def __init__(self, images_dir: str | Path, annotation_json: str | Path, image_ids: list[int], image_size: int = 384, augment: bool = False):
        self.images_dir = Path(images_dir)
        self.data = read_coco(annotation_json)
        self.images = {int(x["id"]): x for x in self.data["images"]}
        self.anns: dict[int, list[dict]] = {}
        for ann in self.data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            self.anns.setdefault(int(ann["image_id"]), []).append(ann)
        self.cat_map = category_id_to_label(self.data)
        missing = [i for i in image_ids if i not in self.images]
        if missing:
            raise ValueError(f"Manifest refers to image ids not present in annotation JSON: {missing[:5]}")
        self.image_ids = [int(i) for i in image_ids]
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        info = self.images[image_id]
        image_path = resolve_image_path(self.images_dir, info["file_name"])
        if not image_path.exists():
            raise FileNotFoundError(f"CarDD image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        mask = Image.new("L", image.size, 0)
        # Paper-described overlap rule: crack takes priority over dent, dent over scratch.
        priority = {2: 0, 1: 1, 3: 2}
        anns = sorted(self.anns.get(image_id, []), key=lambda a: priority.get(self.cat_map.get(int(a["category_id"]), 99), 3))
        for ann in anns:
            cat = int(ann["category_id"])
            if cat not in self.cat_map:
                continue
            _draw_annotation(mask, ann, self.cat_map[cat])
        image, _, _, _, _ = _letterbox_pil(image, self.image_size, is_mask=False)
        mask, _, _, _, _ = _letterbox_pil(mask, self.image_size, is_mask=True)
        if self.augment and torch.rand(()) < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        image_tensor = TF.to_tensor(image)
        mask_tensor = torch.as_tensor(__import__("numpy").array(mask), dtype=torch.long)
        return image_tensor, mask_tensor


class CarDDInstanceDataset(Dataset):
    """TorchVision detection-format dataset: image tensor and instances target."""
    def __init__(self, images_dir: str | Path, annotation_json: str | Path, image_ids: list[int], image_size: int = 512):
        self.images_dir = Path(images_dir)
        self.data = read_coco(annotation_json)
        self.images = {int(x["id"]): x for x in self.data["images"]}
        self.anns: dict[int, list[dict]] = {}
        for ann in self.data["annotations"]:
            if not ann.get("iscrowd", 0):
                self.anns.setdefault(int(ann["image_id"]), []).append(ann)
        self.cat_map = category_id_to_label(self.data)
        self.image_ids = [int(i) for i in image_ids]
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        info = self.images[image_id]
        path = resolve_image_path(self.images_dir, info["file_name"])
        image = Image.open(path).convert("RGB")
        original_w, original_h = image.size
        boxes, labels, masks, areas = [], [], [], []
        for ann in self.anns.get(image_id, []):
            cat_id = int(ann["category_id"])
            if cat_id not in self.cat_map:
                continue
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_map[cat_id])
            one_mask = Image.new("L", (original_w, original_h), 0)
            _draw_annotation(one_mask, ann, 1)
            masks.append(torch.as_tensor(__import__("numpy").array(one_mask) > 0, dtype=torch.uint8))
            areas.append(float(ann.get("area", w * h)))
        image, scale_x, scale_y, pad_left, pad_top = _letterbox_pil(
            image, self.image_size, is_mask=False
        )
        image_tensor = TF.to_tensor(image)
        if boxes:
            box_tensor = torch.tensor(boxes, dtype=torch.float32)
            box_tensor[:, [0, 2]] = box_tensor[:, [0, 2]] * scale_x + pad_left
            box_tensor[:, [1, 3]] = box_tensor[:, [1, 3]] * scale_y + pad_top
            padded_masks = []
            for instance_mask in masks:
                mask_image = Image.fromarray(instance_mask.numpy().astype("uint8") * 255, mode="L")
                mask_image, _, _, _, _ = _letterbox_pil(mask_image, self.image_size, is_mask=True)
                padded_masks.append(torch.as_tensor(__import__("numpy").array(mask_image) > 0, dtype=torch.uint8))
            mask_tensor = torch.stack(padded_masks)
            label_tensor = torch.tensor(labels, dtype=torch.int64)
            area_tensor = torch.tensor(areas, dtype=torch.float32) * scale_x * scale_y
        else:
            box_tensor = torch.zeros((0, 4), dtype=torch.float32)
            mask_tensor = torch.zeros((0, self.image_size, self.image_size), dtype=torch.uint8)
            label_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
        target = {
            "boxes": box_tensor,
            "labels": label_tensor,
            "masks": mask_tensor,
            "image_id": torch.tensor([image_id]),
            "area": area_tensor,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return image_tensor, target
