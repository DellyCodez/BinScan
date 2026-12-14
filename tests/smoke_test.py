from pathlib import Path
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import load_binscan, classify_waste, build_app

model, info = load_binscan(Path(__file__).resolve().parents[1] / "models")
scores, _ = classify_waste(Image.new("RGB", (224, 224), "white"), model, info)
assert list(scores) == info["class_names"]
assert all(np.isfinite(list(scores.values())))
assert abs(sum(scores.values()) - 1.0) < 1e-4
assert build_app(model, info) is not None
print("Model and application smoke test passed.")
