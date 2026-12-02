from pathlib import Path
import argparse, csv
p = argparse.ArgumentParser(description="Create an empty CSV for expert-verified visual severity labels.")
p.add_argument("--output", default="data/annotations/severity_labels_template.csv")
a = p.parse_args()
out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f); writer.writerow(["image_path", "label", "split", "annotator", "label_protocol_version", "notes"])
print("Created:", out)
print("Fill only after you confirm a valid severity label source or apply a documented expert annotation protocol.")
