from PIL import Image
from car_insurance_sba.image_quality import inspect_image_quality

def test_image_quality_dimensions():
    image = Image.new("RGB", (320, 240), (120, 120, 120))
    out = inspect_image_quality(image)
    assert out["width"] == 320
    assert out["height"] == 240
    assert out["passed_basic_checks"] is True
