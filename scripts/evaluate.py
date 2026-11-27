"""Evaluate the approved PCB1 test split once. Keep each completed run intact."""
import argparse
import csv
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from src.detector import (CELL, SIDE, OverlapError, common_area, distance_map, encode, extractor,
                          image_score, patches, prepare, project)
from src.photo_io import file_hash, read_photo, write_json
from src.settings import CALIBRATION, MANIFEST, MODEL, ROOT, VISA, WEIGHTS

METHODS = ("cnn", "rgb")
FREEZE = ROOT / "configs/freeze.json"


def ranking(scores, positives, *, pixel=False):
    """Tie-grouped non-interpolated AP or Mann–Whitney AUROC."""
    order = np.argsort(scores, kind="stable")[::-1]
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order)-1]
    tp = np.cumsum(positives[order], dtype=np.int32)[ends]
    hits = np.diff(tp, prepend=0)
    if not tp[-1]:
        return None
    if pixel:
        return float(np.dot(hits, tp / (ends+1)) / tp[-1])
    fp = ends + 1 - tp
    if not fp[-1]:
        return None
    tied_neg = np.diff(fp, prepend=0)
    return float(np.dot(hits, fp[-1] - fp + tied_neg/2) / (float(tp[-1])*fp[-1]))


def verify_freeze():
    frozen = json.loads(FREEZE.read_text())
    for name, digest in frozen["sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    return frozen


def checked(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"Dataset integrity mismatch: {path}")
    return path


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(destination, cache):
    frozen = verify_freeze()
    if destination.exists() or cache.exists():
        raise FileExistsError("Choose an unused output directory and map cache for this run.")
    destination.mkdir(parents=True)
    cache.mkdir(parents=True)
    calibration = json.loads(CALIBRATION.read_text())
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    reference, = [r for r in rows if r["partition"] == "reference"]
    tests = sorted((r for r in rows if r["partition"] == "test"), key=lambda r:r["image_id"])
    if Counter(r["label"] for r in tests) != {"normal":100, "anomaly":100}:
        raise ValueError("Unexpected test cohort.")
    with read_photo(checked(VISA/reference["image_path"],reference["sha256"])) as img:
        ref = prepare(img)
    device = calibration["device"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    model = extractor(device)
    ref_vectors = {"cnn":encode(ref,model), "rgb":patches(ref)}
    warm = common_area(ref.valid,ref.valid)
    for m in METHODS:
        image_score(distance_map(ref_vectors[m],ref_vectors[m],ref.valid,warm,m),warm)
    predictions, truth = [], []
    pools = {m:[] for m in METHODS}
    for i, row in enumerate(tests):
        record = dict(image_id=row["image_id"], label=row["label"], mask_classes=row["mask_classes"],
                      status="rejected", reason="", valid_cells=0, valid_pixels=0,
                      cnn_score="", cnn_flag="", cnn_ms="", rgb_score="", rgb_flag="", rgb_ms="")
        predictions.append(record)
        image_path = checked(VISA/row["image_path"],row["sha256"])
        is_anomaly = row["label"]=="anomaly"
        if is_anomaly:
            mask_path = checked(VISA/row["mask_path"],row["mask_sha256"])
        try:
            with read_photo(image_path) as img:
                frame = prepare(img)
            valid = common_area(ref.valid,frame.valid)
            _,_,w,h = frame.box
            labels = np.zeros((h,w),bool)
            if is_anomaly:
                with Image.open(mask_path) as mask:
                    if mask.size != frame.original:
                        raise ValueError("Ground truth / query dimension mismatch.")
                    labels = np.asarray(mask.resize((w,h),Image.Resampling.NEAREST)) != 0
            grids, outputs, pixels = {}, {}, {}
            for m in METHODS:
                start = perf_counter()
                query = encode(frame,model) if m=="cnn" else patches(frame)
                grid = distance_map(ref_vectors[m],query,ref.valid,valid,m)
                value = image_score(grid,valid)
                elapsed = (perf_counter()-start)*1000
                grids[m] = grid
                outputs.update({m+"_score":value,m+"_flag":int(value>calibration["methods"][m]["image_threshold"]),
                                m+"_ms":elapsed})
                # Exactly the unpadded content of the 384-square evaluation canvas.
                pixels[m] = project(grid,valid,frame,(w,h))
            keep = np.isfinite(pixels["cnn"])
            if not np.array_equal(keep,np.isfinite(pixels["rgb"])):
                raise AssertionError("Methods have different valid pixels")
            np.savez_compressed(cache/f"{i:03}.npz",valid=valid,**grids)
            for m in METHODS:
                pools[m].append(pixels[m][keep])
            truth.append(labels[keep])
            record.update(status="accepted",valid_cells=int(valid.sum()),valid_pixels=int(keep.sum()),**outputs)
        except (OverlapError,OSError,ValueError,RuntimeError) as exc:
            record["reason"] = f"{type(exc).__name__}: {exc}"
    write_csv(destination/"predictions.csv",predictions)
    accepted = [r for r in predictions if r["status"]=="accepted"]
    if not accepted:
        raise RuntimeError("No comparable images. See rejection reasons in predictions.csv.")
    targets = np.array([r["label"]=="anomaly" for r in accepted])
    masks = np.concatenate(truth)
    metrics = []
    for m in METHODS:
        flags = np.array([r[m+"_flag"] for r in accepted],bool)
        tp,fn = int(sum(flags & targets)), int(sum(~flags & targets))
        fp,tn = int(sum(flags & ~targets)), int(sum(~flags & ~targets))
        metrics.append(dict(method=m,auroc=ranking(np.array([r[m+"_score"] for r in accepted]),targets),
                            precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                            fpr=fp/(fp+tn) if fp+tn else None,tp=tp,fn=fn,fp=fp,tn=tn,
                            detections_per_official_anomalies=tp/100,
                            pixel_ap=ranking(np.concatenate(pools.pop(m)),masks,pixel=True),
                            median_query_ms=float(np.median([r[m+"_ms"] for r in accepted]))))
    write_csv(destination/"metrics.csv",metrics)
    info = dict(protocol_tag=frozen["tag"],freeze_sha256=file_hash(FREEZE),official=200,
                accepted=len(accepted),accepted_by_label=dict(Counter(r["label"] for r in accepted)),
                rejected_by_label={k:sum(r["label"]==k and r["status"]=="rejected" for r in predictions)
                                   for k in ("normal","anomaly")},coverage=len(accepted)/200,
                pixels=len(masks),positive_pixels=int(masks.sum()),reference=reference["image_id"],
                device=calibration["hardware"],torch=torch.__version__,os=platform.platform(),
                timing="One cached-reference warm-up per method. Query tensor/patch creation, CNN forward where applicable, matching and top-1% score; excludes shared decoding, geometry, file I/O and display. GPU output copied to CPU before timing ends.",
                predictions_sha256=file_hash(destination/"predictions.csv"),metrics=metrics)
    write_json(destination/"summary.json",info)
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/heldout")
    parser.add_argument("--cache",type=Path,default=ROOT/"artifacts/heldout-maps")
    args=parser.parse_args()
    run(args.output,args.cache)
