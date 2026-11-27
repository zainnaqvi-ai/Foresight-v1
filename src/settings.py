import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/protocol.json"
CFG = json.loads(PROTOCOL.read_text(encoding="utf-8"))
VISA = ROOT / "artifacts/datasets/visa"
MANIFEST = ROOT / "data/manifests/pcb1.csv"
WEIGHTS = ROOT / "artifacts/weights/resnet18-f37072fd.pth"
MODEL = ROOT / "artifacts/model/resnet18-layer2.onnx"
SMOKE = ROOT / "artifacts/smoke"
CALIBRATION = ROOT / "configs/calibration.json"
