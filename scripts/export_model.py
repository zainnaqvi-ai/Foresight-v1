"""Export the truncated network and create offline browser test vectors."""
import argparse
from urllib.request import urlopen
import shutil
import warnings

import numpy as np
import onnx
import torch
from PIL import Image, ImageDraw

from src.detector import cnn_input, compare, encode, extractor, prepare, project
from src.photo_io import atomic_output, file_hash, write_json
from src.settings import CFG, MODEL, SMOKE, WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true",help="Fetch missing official torchvision weights")
    args = parser.parse_args()
    if args.download and not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True,exist_ok=True)
        with atomic_output(WEIGHTS) as pending, urlopen(CFG["weight_url"],timeout=90) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response,stream)
    model = extractor()
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    SMOKE.mkdir(parents=True,exist_ok=True)
    y,x = np.indices((160,320))
    surface = np.stack((55+(x//12%2)*28,80+(y//16%2)*33,90+(x+y)%32),axis=-1).astype(np.uint8)
    ref_img = Image.fromarray(surface)
    query_img = ref_img.copy()
    ImageDraw.Draw(query_img).rectangle((225,99,274,135),fill=(245,37,19))
    ref_img.save(SMOKE/"reference.png")
    query_img.save(SMOKE/"query.png")
    ref,query = prepare(ref_img),prepare(query_img)
    with atomic_output(MODEL) as pending:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",DeprecationWarning)
            torch.onnx.export(model,cnn_input(ref),str(pending),input_names=["image"],output_names=["layer2"],
                              opset_version=17,dynamo=False,external_data=False)
        graph = onnx.load(pending)
        onnx.checker.check_model(graph)
    rf,qf = encode(ref,model),encode(query,model)
    valid,maps,scores = compare(ref,query,rf,qf)
    cnn_input(query).numpy().astype("<f4").tofile(SMOKE/"input.f32")
    qf.transpose(2,0,1).astype("<f4").tofile(SMOKE/"features.f32")
    for method,grid in maps.items():
        grid.astype("<f4").tofile(SMOKE/(method+".f32"))
        project(grid,valid,query).astype("<f4").tofile(SMOKE/(method+"-original.f32"))
    evidence = dict(onnx_sha256=file_hash(MODEL),bytes=MODEL.stat().st_size,
                    shape=[1,128,48,48],box=query.box,original=query.original,valid_cells=int(valid.sum()),
                    expected_scores=scores, change_bounds=[225,99,274,135],
                    tolerances=dict(input_atol=1e-6,feature_atol=3e-4,feature_rtol=1e-4,
                                    score_map_atol=3e-5,identical_atol=1e-7))
    write_json(SMOKE/"expected.json",evidence)
    print(evidence)


if __name__ == "__main__":
    main()
