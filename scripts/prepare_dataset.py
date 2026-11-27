"""Acquire the official release and prepare only PCB1. No detector is run here."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from hashlib import file_digest
import shutil
import tarfile
from pathlib import PurePosixPath
from urllib.request import urlopen

import numpy as np
from PIL import Image

from src.photo_io import atomic_output, file_hash, pixel_hash, read_photo, write_json
from src.settings import CFG, MANIFEST, VISA

ARCHIVE_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SPLIT_URL = f"https://raw.githubusercontent.com/amazon-science/spot-diff/{CFG['split_revision']}/split_csv/1cls.csv"
COUNTS = {("train", "normal"): 904, ("test", "normal"): 100, ("test", "anomaly"): 100}


def download(url, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as pending, urlopen(url, timeout=90) as stream, pending.open("wb") as out:
        shutil.copyfileobj(stream, out, length=1024*1024)


def load_split(path):
    if file_hash(path) != CFG["split_sha256"]:
        raise ValueError(f"Unexpected official split checksum: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["object"] == "pcb1"]
    counts = Counter((r["split"], r["label"]) for r in rows)
    if counts != COUNTS or len({r["image"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected PCB1 split or duplicate paths: {counts}")
    return rows


def extract(archive, rows):
    wanted = {r[k] for r in rows for k in ("image", "mask") if r[k]}
    seen = set()
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            name = PurePosixPath(member.name).as_posix()
            if name not in wanted:
                continue
            if not member.isfile() or name in seen or ".." in PurePosixPath(name).parts:
                raise ValueError(f"Invalid archive member {name}")
            seen.add(name)
            path = VISA / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                with tar.extractfile(member) as stream:
                    if file_digest(stream,"sha256").hexdigest() != file_hash(path):
                        raise ValueError(f"Existing photo or mask differs from archive: {path}")
                continue
            with tar.extractfile(member) as stream, atomic_output(path) as pending, pending.open("wb") as out:
                shutil.copyfileobj(stream, out)
    if missing := wanted - seen:
        raise ValueError(f"Archive missing {len(missing)} files, including {min(missing)}")


def inspect(rows):
    manifest, thumbs = [], []
    for r in rows:
        path = VISA / r["image"]
        with read_photo(path) as img:
            size = img.size
            pix = pixel_hash(img)
            thumb = img.convert("L").resize((32, 32), Image.Resampling.BOX)
            thumbs.append(np.asarray(thumb, dtype=np.int16).ravel())
        mask_hash, classes = "", ""
        if r["label"] == "anomaly":
            mask_path = VISA / r["mask"]
            with Image.open(mask_path) as mask:
                labels = np.asarray(mask)
                if mask.size != size or labels.ndim != 2:
                    raise ValueError(f"Mask dimensions differ from image: {mask_path}")
                ids = set(np.unique(labels).tolist()) - {0}
                if not ids or not ids <= {1, 2, 3, 4}:
                    raise ValueError(f"Unexpected official mask class IDs {ids}: {mask_path}")
                classes = "|".join(map(str, sorted(ids)))
            mask_hash = file_hash(mask_path)
        elif r["mask"]:
            raise ValueError(f"Unexpected normal mask: {r['mask']}")
        manifest.append(dict(image_id=r["image"], category="pcb1", official_split=r["split"],
                             partition="test" if r["split"] == "test" else "reserve",
                             label=r["label"], image_path=r["image"], mask_path=r["mask"],
                             mask_classes=classes, width=size[0], height=size[1], sha256=file_hash(path),
                             pixel_sha256=pix, mask_sha256=mask_hash, selection_seed=CFG["selection_seed"]))
    return manifest, np.stack(thumbs)


def assign(rows, thumbs):
    # A difference in file encoding must not create two independent samples.
    groups = list(range(len(rows)))
    def root(i):
        while groups[i] != i:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i
    exact_pairs = near_pairs = 0
    for i in range(1, len(rows)):
        delta = np.abs(thumbs[:i] - thumbs[i])
        for j in np.flatnonzero(delta.mean(axis=1) <= 0.5):
            exact = rows[i]["pixel_sha256"] == rows[j]["pixel_sha256"]
            if exact or np.count_nonzero(delta[j] > 2) <= 51:
                groups[root(i)] = root(j)
                exact_pairs += int(exact)
                near_pairs += int(not exact)
    test_groups = {root(i) for i, r in enumerate(rows) if r["official_split"] == "test"}
    ranked = sorted(range(len(rows)), key=lambda i: sha256(
        f"{CFG['selection_seed']}|{rows[i]['image_id']}".encode()).digest())
    used = set(test_groups)
    count = 0
    for i in ranked:
        group = root(i)
        rows[i]["duplicate_group"] = rows[group]["image_id"]
        if rows[i]["official_split"] == "train" and group not in used and count < 1 + CFG["validation_count"]:
            rows[i]["partition"] = "validation" if count else "reference"
            used.add(group)
            count += 1
    if count != 1 + CFG["validation_count"]:
        raise ValueError("Insufficient independent eligible reference/validation groups.")
    selected = {r["duplicate_group"] for r in rows if r["partition"] in ("reference","validation")}
    held = {r["duplicate_group"] for r in rows if r["partition"] == "test"}
    if selected & held or len(selected) != count:
        raise ValueError("Cross-partition group overlap.")
    return dict(exact_pairs_all=exact_pairs, near_pairs_all=near_pairs,
                test_images_in_excess_of_distinct_groups=sum(r["official_split"]=="test" for r in rows)-len(test_groups),
                training_images_grouped_with_test=sum(root(i) in test_groups and r["official_split"]=="train"
                                                      for i,r in enumerate(rows)),
                selected_groups_shared_with_test=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing official inputs")
    args = parser.parse_args()
    archive, split = VISA / "VisA_20220922.tar", VISA / "1cls.csv"
    if args.download:
        download(SPLIT_URL, split)
        download(ARCHIVE_URL, archive)
    source = load_split(split)
    archive_hash = file_hash(archive)
    if archive_hash != CFG["archive_sha256"]:
        raise ValueError(f"VisA archive checksum mismatch: {archive}")
    extract(archive, source)
    rows, thumbs = inspect(source)
    audit = assign(rows, thumbs)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(MANIFEST) as pending, pending.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(archive_url=ARCHIVE_URL, archive_sha256=archive_hash, split_url=SPLIT_URL,
                  split_sha256=file_hash(split), manifest_sha256=file_hash(MANIFEST),
                  counts=dict(Counter(f"{r['partition']}_{r['label']}" for r in rows)),
                  masks=sum(bool(r["mask_path"]) for r in rows), **audit)
    write_json(MANIFEST.with_name("integrity.json"), report)
    print(report)


if __name__ == "__main__":
    main()
