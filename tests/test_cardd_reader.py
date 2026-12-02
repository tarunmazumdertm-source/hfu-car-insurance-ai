import json
from pathlib import Path
from PIL import Image
import torch
from car_insurance_sba.data.cardd import CarDDSemanticDataset, CarDDInstanceDataset

def make_toy_cardd(tmp_path):
    image_dir = tmp_path / "images"; image_dir.mkdir()
    Image.new("RGB", (64, 64), "white").save(image_dir / "toy.jpg")
    ann = {
      "images": [{"id": 1, "file_name": "toy.jpg", "width": 64, "height": 64}],
      "categories": [{"id": 4, "name": "scratch"}],
      "annotations": [{"id": 1, "image_id": 1, "category_id": 4, "bbox": [10, 10, 20, 15], "area": 300, "iscrowd": 0, "segmentation": [[10,10,30,10,30,25,10,25]]}]
    }
    ann_path = tmp_path / "annotations.json"; ann_path.write_text(json.dumps(ann))
    return image_dir, ann_path

def test_semantic_dataset(tmp_path):
    image_dir, ann_path = make_toy_cardd(tmp_path)
    ds = CarDDSemanticDataset(image_dir, ann_path, [1], image_size=32)
    x, y = ds[0]
    assert x.shape == (3, 32, 32)
    assert y.shape == (32, 32)
    assert int(y.max()) == 2

def test_instance_dataset(tmp_path):
    image_dir, ann_path = make_toy_cardd(tmp_path)
    ds = CarDDInstanceDataset(image_dir, ann_path, [1], image_size=32)
    x, target = ds[0]
    assert x.shape == (3, 32, 32)
    assert target["boxes"].shape == (1, 4)
    assert target["masks"].shape == (1, 32, 32)
    assert target["labels"].tolist() == [2]
