import json
from pathlib import Path

import torch
from PIL import Image

from car_insurance_sba.data.cardd import CarDDSemanticDataset, CarDDInstanceDataset


def _make_rectangular_toy_cardd(tmp_path: Path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (64, 32), "white").save(image_dir / "wide.jpg")
    ann = {
        "images": [{"id": 7, "file_name": "wide.jpg", "width": 64, "height": 32}],
        "categories": [{"id": 2, "name": "scratch"}],
        "annotations": [{
            "id": 21,
            "image_id": 7,
            "category_id": 2,
            "bbox": [16, 8, 32, 16],
            "area": 512,
            "iscrowd": 0,
            "segmentation": [[16, 8, 48, 8, 48, 24, 16, 24]],
        }],
    }
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(ann))
    return image_dir, annotation_path


def test_semantic_loader_preserves_aspect_ratio_and_pads(tmp_path):
    image_dir, annotation_path = _make_rectangular_toy_cardd(tmp_path)
    dataset = CarDDSemanticDataset(image_dir, annotation_path, [7], image_size=32)
    image, mask = dataset[0]

    assert image.shape == (3, 32, 32)
    assert mask.shape == (32, 32)
    # 64x32 fits as 32x16, centred vertically in a 32x32 canvas.
    assert torch.count_nonzero(image[:, :8, :]) == 0
    assert torch.count_nonzero(image[:, 24:, :]) == 0
    rows, cols = torch.where(mask == 2)
    assert int(rows.min()) >= 12 and int(rows.max()) <= 20
    assert int(cols.min()) >= 8 and int(cols.max()) <= 24


def test_instance_loader_preserves_aspect_ratio_and_transforms_boxes(tmp_path):
    image_dir, annotation_path = _make_rectangular_toy_cardd(tmp_path)
    dataset = CarDDInstanceDataset(image_dir, annotation_path, [7], image_size=32)
    image, target = dataset[0]

    assert image.shape == (3, 32, 32)
    assert target["masks"].shape == (1, 32, 32)
    # Original [16, 8, 48, 24] scales by 0.5 and receives 8px top padding.
    expected = torch.tensor([[8.0, 12.0, 24.0, 20.0]])
    assert torch.allclose(target["boxes"], expected)
    assert torch.count_nonzero(target["masks"][:, :8, :]) == 0
    assert torch.count_nonzero(target["masks"][:, 24:, :]) == 0
