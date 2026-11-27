"""Reference-to-query matching on one shared, letterboxed 48 by 48 grid."""
from dataclasses import dataclass
from math import ceil, floor

import numpy as np
import torch
from torchvision.models import resnet18

from .photo_io import file_hash
from .settings import CFG, WEIGHTS

SIDE, CELL = CFG["side"], CFG["cell"]
GRID = SIDE // CELL


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray  # HWC sRGB in [0,1]
    original: tuple
    box: tuple  # left, top, resized width and height
    valid: np.ndarray


class OverlapError(ValueError):
    pass


def axis_samples(inputs, outputs):
    pos = np.clip((np.arange(outputs) + 0.5) * inputs / outputs - 0.5, 0, inputs-1)
    lo = np.floor(pos).astype(int)
    return lo, np.minimum(lo+1,inputs-1), pos-lo


def prepare(image):
    source = np.asarray(image.convert("RGB"))
    w, h = image.size
    scale = SIDE / max(w,h)
    rw, rh = max(1,floor(w*scale+0.5)), max(1,floor(h*scale+0.5))
    x, y = (SIDE-rw)//2, (SIDE-rh)//2
    x0,x1,fx = axis_samples(w,rw)
    y0,y1,fy = axis_samples(h,rh)
    # Pixel-center bilinear sampling with one rounding step shared with the browser.
    fx,fy = fx[None,:,None],fy[:,None,None]
    top = source[y0[:,None],x0]*(1-fx) + source[y0[:,None],x1]*fx
    bottom = source[y1[:,None],x0]*(1-fx) + source[y1[:,None],x1]*fx
    rgb = np.empty((SIDE,SIDE,3),dtype=np.uint8)
    rgb[:] = CFG["padding_rgb"]
    rgb[y:y+rh,x:x+rw] = np.floor(top*(1-fy)+bottom*fy+0.5).astype(np.uint8)
    start = np.arange(GRID)*CELL
    valid = ((start >= y) & (start+CELL <= y+rh))[:,None] & ((start >= x) & (start+CELL <= x+rw))[None,:]
    return Frame(rgb.astype(np.float32)/255, (w,h), (x,y,rw,rh), valid)


def extractor(device="cpu"):
    if file_hash(WEIGHTS) != CFG["weight_sha256"]:
        raise ValueError(f"Unexpected ResNet18 checkpoint: {WEIGHTS}")
    complete = resnet18(weights=None)
    complete.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    trunk = torch.nn.Sequential(complete.conv1, complete.bn1, complete.relu, complete.maxpool,
                                complete.layer1, complete.layer2)
    return trunk.requires_grad_(False).eval().to(device)


def cnn_input(frame):
    mean, std = (np.asarray(CFG[k],np.float32) for k in ("mean","std"))
    return torch.from_numpy(((frame.rgb-mean)/std).transpose(2,0,1).copy()).unsqueeze(0)


def normalize(features):
    norms = np.linalg.norm(features,axis=-1,keepdims=True)
    return np.divide(features, norms, out=np.zeros_like(features), where=norms > CFG["eps"])


@torch.inference_mode()
def encode(frame, model):
    tensor = cnn_input(frame).to(next(model.parameters()).device)
    features = model(tensor)[0].permute(1,2,0).cpu().contiguous().numpy()
    if features.shape != (GRID,GRID,128) or not np.isfinite(features).all():
        raise ValueError(f"Invalid CNN features: {features.shape}")
    return features


def patches(frame):
    return frame.rgb.reshape(GRID,CELL,GRID,CELL,3).transpose(0,2,1,3,4).reshape(GRID,GRID,-1)


def neighbors(shape):
    h,w = shape
    radius = CFG["radius"]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            ty,tx = slice(max(0,-dy),min(h,h-dy)),slice(max(0,-dx),min(w,w-dx))
            ry,rx = slice(max(0,dy),min(h,h+dy)),slice(max(0,dx),min(w,w+dx))
            yield (ty,tx),(ry,rx)


def common_area(reference, query):
    eligible = np.zeros_like(query)
    for t,r in neighbors(query.shape):
        eligible[t] |= reference[r]
    valid = query & eligible
    n = int(valid.sum())
    required = max(CFG["min_cells"],ceil(CFG["min_fraction"]*max(reference.sum(),query.sum())))
    if n < required:
        raise OverlapError(f"These images cannot be reliably compared. Please provide images with "
                           f"more similar framing. Usable cells: {n}, required: {required}.")
    return valid


def distance_map(ref, test, ref_valid, valid, method):
    if method == "cnn":
        ref, test = normalize(ref), normalize(test)
    elif method != "rgb":
        raise ValueError(f"Unknown method {method}")
    best = np.full(valid.shape,np.inf,np.float32)
    for t,r in neighbors(valid.shape):
        candidates = valid[t] & ref_valid[r]
        diff = test[t]-ref[r]
        scores = (0.5*np.sum(diff*diff,axis=-1) if method=="cnn" else np.mean(np.abs(diff),axis=-1))
        np.minimum(best[t],scores,out=best[t],where=candidates)
    if not np.isfinite(best[valid]).all():
        raise ValueError("A valid grid cell has no finite candidate score.")
    best[~valid] = np.nan
    return best


def image_score(scores, valid):
    values = scores[valid]
    if not len(values) or not np.isfinite(values).all():
        raise OverlapError("No finite comparison score for the usable area.")
    k = max(1,ceil(CFG["top_fraction"]*len(values)))
    return float(np.partition(values,-k)[-k:].mean(dtype=np.float64))


def compare(reference, query, ref_features, query_features):
    valid = common_area(reference.valid,query.valid)
    maps = {"cnn": distance_map(ref_features,query_features,reference.valid,valid,"cnn"),
            "rgb": distance_map(patches(reference),patches(query),reference.valid,valid,"rgb")}
    return valid, maps, {key:image_score(value,valid) for key,value in maps.items()}


def project(scores, valid, frame, size=None):
    """Map grid scores to a query-aligned raster; NaN denotes unusable pixels."""
    w,h = size or frame.original
    left,top,rw,rh = frame.box
    px = left+(np.arange(w)+0.5)*rw/w
    py = top+(np.arange(h)+0.5)*rh/h
    gx,gy = np.clip(px/CELL-0.5,0,GRID-1),np.clip(py/CELL-0.5,0,GRID-1)
    xx,yy = np.floor(gx).astype(int),np.floor(gy).astype(int)
    weight = np.zeros((h,w),np.float64)
    total = np.zeros_like(weight)
    for ys,wy in ((yy,1-(gy-yy)),(np.minimum(yy+1,GRID-1),gy-yy)):
        for xs,wx in ((xx,1-(gx-xx)),(np.minimum(xx+1,GRID-1),gx-xx)):
            keep = valid[ys[:,None],xs]
            coeff = wy[:,None]*wx*keep
            total += np.where(keep,scores[ys[:,None],xs],0)*coeff
            weight += coeff
    usable = valid[(py//CELL).astype(int)[:,None],(px//CELL).astype(int)]
    return np.divide(total,weight,out=np.full_like(total,np.nan),where=usable & (weight>0)).astype(np.float32)
