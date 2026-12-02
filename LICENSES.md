# Provenance, attribution and model release

## VisA PCB1

Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer released the Visual Anomaly (VisA) dataset with *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (ECCV 2022). Foresight uses PCB1 from the 2022-09-22 AWS release and the authors' one-class split at commit `2a692ab575001cbde74d402d897a7286086c6199`. The data license is CC BY 4.0. The project selects reference and calibration partitions, resizes images and converts the original positive mask IDs to binary defects for evaluation. The manifest preserves the original relative paths. [Official registry](https://registry.opendata.aws/visa/) · [Dataset license](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/LICENSE-DATASET) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

The two demo photos derive from PCB1 `Normal/0298.JPG` and `Anomaly/002.JPG`. The display asset `frontend/public/examples/query-mask.png` derives from `pcb1/Data/Masks/Anomaly/002.png`. It preserves the official annotation at the query preview size using nearest-neighbor resampling. Positive pixels are colored yellow and other pixels are transparent. The web app uses this CC BY 4.0 derivative solely for side-by-side display of the built-in benchmark result. The results figure resizes official photographs and adds ground truth and computed heatmaps. These visual derivatives are shared under CC BY 4.0 with attribution in both the report and the app's Credits page. Original photos and masks stay in local artifacts.

## Frozen ResNet18 parameters

The source is torchvision `ResNet18_Weights.IMAGENET1K_V1`, trained on ImageNet-1K. The local exporter keeps the stem through layer2 and removes later stages and the classifier. [Versioned model source](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/resnet.py) · [Official weight documentation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html)

| Artifact | SHA-256 |
|---|---|
| Original checkpoint | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| Layer2 ONNX export, 2,732,478 bytes | `c210e8e7ef122735f77bb766ed49a29b9d98cc79d36d1f194958efc47a742d35` |

**Reviewed 2 December 2026.** Public redistribution of the frozen export remains unconfirmed. Torchvision 0.24.1 identifies the source file and its ImageNet weights. Its BSD-3-Clause license describes the software. Its separate pretrained-model notice directs users to determine model-specific permissions, including terms that may arise from the training data. The ImageNet agreement concerns access to and use of its database. It does not settle the license of this file. The downstream timm card labels the original torchvision weights BSD-3-Clause, but I found no corresponding original-publisher grant that expressly covers this public redistribution. The scope of any permission remains open. [Versioned pretrained-model notice](https://github.com/pytorch/vision/blob/v0.24.1/README.md#pre-trained-model-license) · [Versioned software license](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE) · [ImageNet access agreement](https://image-net.org/accessagreement) · [timm model card](https://huggingface.co/timm/resnet18.tv_in1k/raw/main/README.md)

**Recommended release path.** Keep the frozen export and obtain terms from the publisher or responsible rights holder that cover public serving of its truncated ONNX parameters on Netlify. If placing the ONNX file on GitHub, confirm that distribution channel too. The local and release builds already load the exact asset automatically from the site's own origin, check its SHA-256 and ask visitors for two photos. The repository is ready for source publication now. The public app build requires the model in its release location.

| Acquisition option | Effect on release |
|---|---|
| Include the cleared export as a static asset | Simplest option. The build verifies the digest and the deployed browser loads it. Same model, experiment and privacy behavior. |
| Fetch the weights or ONNX during a Netlify build | Netlify would still send the resulting model bytes to visitors. An official download, conversion, private build cache or private Git repository supplies no additional redistribution permission. This route would also add a build-time network dependency. |
| Fetch directly in each visitor's browser | The official asset is a PyTorch checkpoint. I found no verified, publisher-authorized browser endpoint for the exact truncated ONNX file. Direct third-party loading would require appropriate terms, a stable CORS-enabled endpoint, checksum verification and a change to the self-hosted loading policy. |
| Change the weights | A different checkpoint would require approval, calibration and a new evaluation. The current benchmark applies to the frozen parameters only. |

**Draft for the project owner to send to the publisher.** The versioned model source above identifies the PyTorch-hosted checkpoint.

> I’m building Foresight, a portfolio app that compares two photos in the visitor’s browser. I used torchvision ResNet18 IMAGENET1K_V1 from https://download.pytorch.org/models/resnet18-f37072fd.pth and exported its stem through layer2 to ONNX. The export’s SHA-256 is `c210e8e7ef122735f77bb766ed49a29b9d98cc79d36d1f194958efc47a742d35`. Which terms cover modifying and redistributing these pretrained parameters? May I include this export in a public GitHub repository and serve it to visitors through Netlify? Please identify the rights holder, applicable license, attribution requirements and any restrictions on use.

**After clearance.** Keep the grant and add the required public attribution or license notices. Place the cleared bytes at `frontend/model/resnet18-layer2.onnx` as described in the README. Both original weight formats are ignored by default. The release build reads only this designated file. The private local build reads `artifacts/model/resnet18-layer2.onnx` and writes `frontend/dist-local/`. Only the designated release asset should be added to Git, and only if the grant covers GitHub distribution.

## Software, fonts and original work

| Component | License and distribution |
|---|---|
| ONNX Runtime Web 1.23.2 | MIT with third-party components. The app self-hosts the WASM-only JS entry, its glue module and the WASM binary. The Microsoft license and third-party text in `frontend/public/notices/` are copied from Microsoft's version-matched 1.23.2 Python wheel (`onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt`). [Runtime distribution](https://www.npmjs.com/package/onnxruntime-web/v/1.23.2) · [Versioned Microsoft wheel](https://pypi.org/project/onnxruntime/1.23.2/) |
| React, React DOM and Scheduler | MIT. The build copies the license from each installed package into the published notices directory. [React](https://github.com/facebook/react/blob/main/LICENSE) |
| DM Sans | SIL Open Font License 1.1. The bundled Latin variable font credits the DM Sans Project Authors. The build copies the font's OFL text. [Font source and license](https://github.com/google/fonts/tree/main/ofl/dmsans) |
| Build and browser test tools | Vite uses MIT, TypeScript and Playwright Core use Apache-2.0. Their tools run during development or verification. [Vite](https://github.com/vitejs/vite/blob/main/LICENSE) · [TypeScript](https://github.com/microsoft/TypeScript/blob/main/LICENSE.txt) · [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) |
| PyTorch and torchvision | BSD-style code licenses with bundled component notices. [PyTorch](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) · [torchvision](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE) |
| Scientific Python and codecs | NumPy BSD-3-Clause with component notices, Pillow MIT-CMU, Pillow-Heif BSD-3-Clause with separate codec notices. [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) · [Pillow-Heif](https://github.com/bigcat88/pillow_heif/blob/master/LICENSE.txt) |
| Export tools | ONNX and ml_dtypes Apache-2.0, protobuf BSD-3-Clause. [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) · [ml_dtypes](https://github.com/jax-ml/ml_dtypes) · [protobuf](https://github.com/protocolbuffers/protobuf/blob/main/LICENSE) |

Foresight's interface icons and logo use project-authored vector paths. The project owner has not selected a public license for the original application code.
