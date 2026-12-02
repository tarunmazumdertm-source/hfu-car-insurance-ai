from PIL import Image, ImageStat

def inspect_image_quality(image: Image.Image) -> dict:
    image = image.convert("RGB")
    width, height = image.size
    mean_brightness = sum(ImageStat.Stat(image.convert("L")).mean) / 1.0
    issues = []
    if min(width, height) < 160:
        issues.append("image_resolution_low")
    if mean_brightness < 25:
        issues.append("image_very_dark")
    if mean_brightness > 245:
        issues.append("image_overexposed_possible")
    return {
        "width": width,
        "height": height,
        "brightness_mean": round(mean_brightness, 2),
        "passed_basic_checks": len(issues) == 0,
        "issues": issues,
        "note": "Basic metadata/brightness checks only; blur and focus are not validated.",
    }
