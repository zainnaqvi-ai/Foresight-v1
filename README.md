# Foresight v1

Foresight compares one normal reference image with one query image. It runs a frozen ResNet18 and a traditional RGB patch comparison on the same spatial grid. Each method returns a continuous deviation map and a numerical score. The benchmark tests whether learned features improve defect inspection across images of one PCB design.

## Checkpoint 1

**Passed on 27 November 2026. Awaiting approval for frozen evaluation.** Seed 2026 selected `pcb1/Data/Images/Normal/0298.JPG` as the reference. All 40 independent validation selections were scored on the RTX 3000 Ada. The integrity check found 100 normal and 100 anomalous held-out images with all 100 supplied anomaly masks. It found zero duplicate-group overlaps. Those 200 test images have not been scored.

| Method | Image threshold | Spatial highlighting threshold | Fixed heatmap range | Validation false alarms |
|---|---:|---:|---:|---:|
| Frozen ResNet18 layer2 | 0.656584 | 0.566681 | 0–0.649659 | 2 / 40 (5%) |
| RGB patch differences | 0.379134 | 0.298346 | 0–0.360743 | 2 / 40 (5%) |

The table rounds values for reading. The calibration JSON preserves the values used for decisions. Each validation query had 1,728 comparable cells. Nine Python correctness checks passed across the checkpoint runs. In the calibrated Edge/WASM check, identical inputs produced a score of zero and zero highlighted pixels for both methods. On the off-center synthetic change, the maximum absolute Python/browser CNN feature difference was 0.00000477. Calibration establishes the operating points. Relative defect-detection performance awaits the held-out evaluation.

The Python detector, PCB1 preparation and calibration scripts, local ONNX exporter and real browser inference harness are implemented. The held-out benchmark and finished two-upload application require Checkpoint 2 approval. The approval concerns evaluation on 100 normal and 100 anomalous official test images. Local feasibility tests use synthetic fixtures, including an identical pair and a non-square image with a known off-center edit. [Protocol and equations](PROJECT_SPEC.md) · [Dataset selection](docs/DATASET_RECOMMENDATION.md) · [Licenses and model provenance](LICENSES.md)

| Evidence | Contents |
|---|---|
| [Partition manifest](data/manifests/pcb1.csv) and [integrity check](data/manifests/integrity.json) | Original relative paths, selected and reserve rows, hashes, labels, mask paths and duplicate groups |
| [Configuration](configs/protocol.json) and [validation calibration](configs/calibration.json) | Reference ID, fixed thresholds, heatmap limits, counts and reproducibility hashes |
| [Validation scores](reports/validation.csv) | One row per normal calibration query, with both scores and the comparable area |
| [Browser smoke result](reports/browser-smoke.json) | Actual browser, tensor shape, model size, measured parity errors, identical-pair scores and non-square localization |

## Run locally

Open PowerShell at `E:\Foresight 1`. The existing Windows Python 3.13 virtual environment includes the pinned dependencies. Node 24, npm and an installed Edge or Chrome support the browser smoke test. On another machine, create a Python 3.13 environment at `.venv`, install `requirements.txt` and use `npm.cmd --prefix frontend ci` for the locked JavaScript packages.

```powershell
Set-Location -LiteralPath 'E:\Foresight 1'
& '.\.venv\Scripts\python.exe' -m scripts.check_environment
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
& '.\.venv\Scripts\python.exe' -m scripts.prepare_dataset --download
& '.\.venv\Scripts\python.exe' -m scripts.export_model --download
& '.\.venv\Scripts\python.exe' -m scripts.calibrate
npm.cmd --prefix frontend run smoke
```

Preparation retrieves the official release and pinned split if missing. It verifies the archive and extracts PCB1 under `artifacts/datasets/visa`. Calibration opens only selected normal training images. The export command creates the truncated network and test vectors under `artifacts`. The smoke command starts a temporary loopback server, runs the model in headless Chromium using local WebAssembly assets, checks the outputs, then closes the server and browser. Use `FORESIGHT_BROWSER` to select a different installed Chromium executable.

## Reading the scores

A CNN learns filters that respond to visual patterns. ResNet18 offers a small, widely used architecture. Its early residual blocks preserve the spatial grid. ReLU passes positive activations, batch normalization uses stored training statistics during inference, and skip connections let a block add a learned adjustment to its input. Frozen weights retain the representation learned from ImageNet. The independent Foresight work is the local comparison, calibration and controlled evaluation pipeline.

Each grid cell has 128 feature values. L2 normalization compares their direction. Half the squared Euclidean distance between unit vectors equals one minus their cosine similarity. Searching one neighboring cell in each direction allows about eight pixels of displacement at the input scale. RGB uses the same eligible neighbors and compares pixel intensities directly. The highest 1% mean gives a few unusual regions influence while reducing sensitivity to a single extreme value. Fixed heatmap scaling lets the same color represent the same score across images for each method.

AUROC measures ranking across thresholds. At a chosen threshold, precision measures how many flagged boards are defective, recall measures how many defective boards were flagged, and FPR measures how many normal boards were flagged. Pixel average precision summarizes the precision–recall curve when ranking valid pixels by their continuous scores. Held-out results will determine which method performed better and which defects each missed.

## Scope and authorship

The public dataset's authors supplied the photographs and labels. The project owner approves checkpoints, studies the methodology, interprets the results and reviews the final Discussion and Limitations. OpenAI Codex assisted with dataset investigation, implementation, validation and documentation. The earlier manual capture utilities are archived locally. The application design uses local browser inference with the user's own reference. Its scores indicate visual difference. Their performance on arbitrary uploads is unverified, and the PCB1 thresholds are specific to this benchmark.
