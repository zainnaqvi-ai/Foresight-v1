# Provenance and use

## VisA PCB1

Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer released the Visual Anomaly (VisA) dataset with their ECCV 2022 paper *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*. Foresight uses the PCB1 subset from the 2022-09-22 AWS release and the authors' one-class split at commit `2a692ab575001cbde74d402d897a7286086c6199`. Data is CC BY 4.0. Reuse, including commercial reuse, requires appropriate attribution, a license link and identification of modifications. Foresight selects a reference and a calibration partition, resizes images, and derives binary evaluation masks from the original class IDs. The original data remains local. The split and archive digests are in the protocol. [Official registry](https://registry.opendata.aws/visa/) · [Data license](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/LICENSE-DATASET) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Pretrained CNN

Source checkpoint: torchvision `ResNet18_Weights.IMAGENET1K_V1`, ImageNet-1K pretraining, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. The exporter drops the later residual stages and classifier and retains the frozen parameters through layer2. The local ONNX checksum and size are in the browser smoke report. [Versioned torchvision model definition](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/resnet.py) · [Weight documentation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html)

**Public model distribution remains a release question.** The timm card for the original torchvision weights identifies BSD-3-Clause. Torchvision's own pretrained-model notice directs users to check the terms for specific weights. I did not establish an explicit redistribution grant from the original publisher for this exact exported artifact. The current exporter and local ONNX test allow reproducible local evaluation. Before placing the ONNX binary on GitHub or Netlify, confirm a grant covering distribution of the truncated weights and retain the required notices. If that cannot be established, a developer-published Apache-2.0 ImageNet ResNet18 checkpoint is an alternative to propose for approval **before** a new calibration and benchmark. It changes the weights and could change results. [Torchvision notice](https://github.com/pytorch/vision#pre-trained-model-license) · [Original-weight timm card](https://huggingface.co/timm/resnet18.tv_in1k) · [Alternative checkpoint](https://huggingface.co/timm/resnet18.a1_in1k)

## Software

| Dependency | License or notices |
|---|---|
| PyTorch and torchvision | BSD-style licenses with bundled binary component notices. [PyTorch](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) · [torchvision](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE) |
| NumPy | BSD-3-Clause with additional bundled notices. [License](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Pillow and Pillow-Heif | Pillow MIT-CMU, Pillow-Heif BSD-3-Clause, with separate codec notices. [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) · [Pillow-Heif](https://github.com/bigcat88/pillow_heif/blob/master/LICENSE.txt) |
| ONNX export | ONNX and ml_dtypes Apache-2.0, protobuf BSD-3-Clause. [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) · [ml_dtypes](https://github.com/jax-ml/ml_dtypes) · [protobuf](https://github.com/protocolbuffers/protobuf/blob/main/LICENSE) |
| Browser inference and testing | ONNX Runtime Web MIT with third-party notices. Playwright Core Apache-2.0 is a development dependency. Preserve applicable notices when bundling runtime assets. [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) · [Third-party notices](https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt) · [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) |

No third-party decorative frontend assets are included in the feasibility harness. A public license for the student's original project code has not been selected.
