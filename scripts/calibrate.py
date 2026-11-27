"""Calibrate on 40 normal examples. The test partition has no scoring path here."""
import csv
import json
import platform

import numpy as np
import torch

from src.detector import compare, encode, extractor, prepare
from src.photo_io import atomic_output, file_hash, read_photo, write_json
from src.settings import CALIBRATION, CFG, MANIFEST, PROTOCOL, ROOT, VISA


def thresholds(image_scores, cells):
    ordered = np.sort(np.asarray(image_scores,dtype=np.float64))
    if len(ordered) != CFG["validation_count"] or not np.isfinite(ordered).all():
        raise ValueError("Calibration requires 40 accepted normal scores.")
    threshold = float(ordered[CFG["threshold_rank"]-1])
    points = np.concatenate(cells)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite validation cell scores.")
    spatial, upper = np.quantile(points,[CFG["spatial_quantile"],CFG["display_quantile"]],
                                 method="inverted_cdf")
    alarm_count = int((ordered > threshold).sum())
    return dict(image_threshold=threshold, spatial_threshold=float(spatial),
                display_min=0, display_max=max(float(upper),CFG["eps"]),
                validation_false_alarms=alarm_count, validation_count=len(ordered),
                validation_fpr=alarm_count/len(ordered), valid_cell_observations=len(points))


def load_normal(row):
    if row["official_split"] != "train" or row["label"] != "normal" or row["partition"] not in {"reference","validation"}:
        raise ValueError("Calibration can open only selected official training normals.")
    path = VISA / row["image_path"]
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"Source changed after preparation: {path}")
    with read_photo(path) as image:
        return prepare(image)


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    integrity = json.loads(MANIFEST.with_name("integrity.json").read_text())
    if integrity["manifest_sha256"] != file_hash(MANIFEST):
        raise ValueError("Manifest differs from its verified snapshot.")
    with MANIFEST.open(encoding="utf-8",newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["partition"] in {"reference","validation"}]
    reference_row, = [r for r in selected if r["partition"]=="reference"]
    validation = [r for r in selected if r["partition"]=="validation"]
    if len(validation) != 40 or len({r["duplicate_group"] for r in selected}) != 41:
        raise ValueError("Unexpected calibration partition.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = extractor(device)
    ref = load_normal(reference_row)
    ref_features = encode(ref,model)
    cells = {"cnn":[], "rgb":[]}
    records = []
    for row in validation:
        frame = load_normal(row)
        valid,maps,scores = compare(ref,frame,ref_features,encode(frame,model))
        for method in cells:
            cells[method].append(maps[method][valid])
        records.append(dict(image_id=row["image_id"],valid_cells=int(valid.sum()),**scores))
    results = {m:thresholds([r[m] for r in records],cells[m]) for m in cells}
    scores_file = ROOT / "reports/validation.csv"
    scores_file.parent.mkdir(exist_ok=True)
    with atomic_output(scores_file) as tmp, tmp.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    report = dict(methods=results,reference=reference_row["image_id"],device=device,
                  hardware=torch.cuda.get_device_name() if device=="cuda" else platform.processor(),
                  torch=str(torch.__version__), manifest_sha256=file_hash(MANIFEST),
                  protocol_sha256=file_hash(PROTOCOL), scores_sha256=file_hash(scores_file))
    report["implementation_sha256"] = {name:file_hash(ROOT / name) for name in
                                      ("src/detector.py","src/photo_io.py","scripts/calibrate.py",
                                       "scripts/prepare_dataset.py","frontend/src/inspection.mjs")}
    write_json(CALIBRATION,report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
