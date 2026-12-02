"""Render the predeclared cases from saved results without running either detector."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.detector import prepare, project
from src.photo_io import read_photo
from src.settings import CALIBRATION, MANIFEST, ROOT, VISA

OUT = ROOT / "reports/heldout"
DEMO = ROOT / "frontend/public/examples"
COLORS = np.array([[18,42,104],[17,121,153],[98,201,168],[253,215,101],[226,65,47]])


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def preview(row):
    with read_photo(VISA / row["image_path"]) as source:
        frame = prepare(source)
    x,y,w,h = frame.box
    rgb = np.rint(255 * frame.rgb[y:y+h,x:x+w]).astype(np.uint8)
    return frame, Image.fromarray(rgb)


def save_demo_mask(query, size):
    with Image.open(VISA / query["mask_path"]) as original:
        labels = original.resize(size, Image.Resampling.NEAREST)
    alpha = Image.fromarray((np.asarray(labels) != 0).astype(np.uint8) * 255)
    overlay = Image.new("RGBA", size, "#ffd34d")
    overlay.putalpha(alpha)
    overlay.save(DEMO / "query-mask.png", optimize=True)


def render():
    manifest = {r["image_id"]:r for r in rows(MANIFEST)}
    settings = json.loads(CALIBRATION.read_text())["methods"]
    results = rows(OUT/"predictions.csv")
    cases = {
        "Correct normal": lambda pos,a,b:not pos and not a and not b,
        "Detected by both": lambda pos,a,b:pos and a and b,
        "Missed by both": lambda pos,a,b:pos and not a and not b,
        "False alarm": lambda pos,a,b:not pos and (a or b),
        "Methods disagree": lambda pos,a,b:a != b,
    }
    selected = {}
    for title, match in cases.items():
        for i,r in enumerate(results):
            if r["status"]=="accepted" and match(r["label"]=="anomaly",int(r["cnn_flag"]),int(r["rgb_flag"])):
                selected[title] = (i,r)
                break
    canvas = Image.new("RGB",(1168,100+230*len(selected)),"#f8f9f5")
    draw = ImageDraw.Draw(canvas)
    font = lambda size: ImageFont.load_default(size=size)
    draw.text((24,15),"VisA PCB1  /  Frozen inspection results",font=font(27),fill="#142822")
    for x, label in zip([24,310,596,882],["Test image","Ground truth (red)","ResNet18 heatmap","RGB patch heatmap"]):
        draw.text((x,63),label,font=font(17),fill="#354842")
    labels = []
    for idx,(title,(i,r)) in enumerate(selected.items()):
        source=manifest[r["image_id"]]
        frame,img=preview(source)
        if source["mask_path"]:
            with Image.open(VISA/source["mask_path"]) as mask:
                binary=mask.resize(img.size,Image.Resampling.NEAREST).point(lambda v:255 if v else 0).convert("L")
        else: binary=Image.new("L",img.size)
        gt=Image.composite(Image.new("RGB",img.size,"#ff194c"),img,binary)
        panels=[img,gt]
        with np.load(ROOT/"artifacts/heldout-maps"/f"{i:03}.npz") as maps:
            for key in ("cnn","rgb"):
                values=project(maps[key],maps["valid"],frame,img.size)
                t=np.nan_to_num(np.clip(values/settings[key]["display_max"],0,1))*4
                c=np.minimum(t.astype(int),3)
                f=(t-c)[...,None]
                colored=COLORS[c]*(1-f)+COLORS[c+1]*f
                overlay=np.where(np.isfinite(values)[...,None],.66*colored+.34*np.asarray(img),np.asarray(img))
                panels.append(Image.fromarray(overlay.astype(np.uint8)))
        top=96+idx*230
        for x,panel in zip([24,310,596,882],panels):
            panel.thumbnail((266,178),Image.Resampling.LANCZOS)
            canvas.paste(panel,(x,top))
        filename=Path(r["image_id"]).name
        text=f"{title}   /   {r['label']} {filename}      CNN {float(r['cnn_score']):.4f}     RGB {float(r['rgb_score']):.4f}"
        draw.text((24,top+182),text,font=font(15),fill="#28392f")
        labels.append(text)
    canvas.save(OUT/"examples.png",optimize=True)
    reference,= [r for r in manifest.values() if r["partition"]=="reference"]
    query=manifest[selected["Detected by both"][1]["image_id"]]
    DEMO.mkdir(parents=True,exist_ok=True)
    pair={}
    for key,r in [("reference",reference),("query",query)]:
        _,img=preview(r)
        img.save(DEMO/(key+".png"),optimize=True)
        if key == "query":
            save_demo_mask(r, img.size)
        pair[key]=Path(r["image_id"]).name+" · PCB1"
    (DEMO/"pair.json").write_text(json.dumps(pair,indent=2)+"\n",encoding="utf8")
    print("\n".join(labels))
    print(pair)


if __name__ == "__main__":
    render()
