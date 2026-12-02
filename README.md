# Foresight v1

Foresight compares one normal reference photo with one test photo. A frozen ResNet18 and an RGB patch baseline each produce a visual difference score, a red overlay showing differences from the reference, a heatmap and a short location description. The React application runs the model and both comparisons in a browser worker. Photos stay in the browser.

**On VisA PCB1, the CNN achieved 0.8080 image AUROC and RGB achieved 0.7934.** All 200 official images were scored. At the frozen thresholds the CNN found 36 of 100 defects with 11 false alarms. RGB found nine with three false alarms. The AUROC advantage was 1.46 percentage points on this cohort. Statistical significance has not been established. The CNN detected four times as many defects at these thresholds, and both methods missed most defects. Localization was weak. [Full comparison, representative heatmaps and failures](reports/heldout/RESULTS.md) · [Raw predictions](reports/heldout/predictions.csv)

## Open the verified local app

The verified production build is already on disk in this workspace. From PowerShell, start its loopback server with the commands below. Node **24.19.0** was used for local and release packaging.

```powershell
Set-Location -LiteralPath 'E:\Foresight 1'
npm.cmd --prefix frontend run preview:local -- --host 127.0.0.1 --port 4173 --strictPort
```

To rebuild after a source change run `npm.cmd --prefix frontend run build:local` first. A fresh checkout needs `npm.cmd --prefix frontend ci` and the local export described below.

Open [the local production preview](http://127.0.0.1:4173/). Choose **Analyze pair** for the VisA example, or replace both photos. An ordinary JPEG, PNG or WebP is accepted up to 30 MiB and 32 megapixels. The app uses the actual supplied reference for every run. Choose **ResNet18** or **RGB patches**, then **Visual differences** or **Heatmap**. For the built-in pair, the adjacent **Official ground truth** panel shows VisA’s bent-pin annotation in yellow on the same test photograph. Replacing either photo removes this annotation. A local highlight can appear below the image-level alarm threshold. Reset clears the pair and its result.

The UI shows raw deviation, with fixed display limits per method. A score has no probability or defect-severity interpretation. Keep the object in the same orientation at a similar viewpoint, scale and lighting. The local search tolerates about eight input pixels of displacement and cannot align a half-turn. In the built-in example the reference pins point up and the query pins point down. Both methods flagged the image. Only the CNN overlay overlapped the bent pin, and most of its highlights fell elsewhere. The location sentence describes where the most pixels exceeded the spatial threshold. Everyday photos are exploratory. The overlap check can reject incompatible framing but cannot verify object identity.

## What was validated

| Evidence | Result |
|---|---|
| [VisA manifest](data/manifests/pcb1.csv) and [integrity record](data/manifests/integrity.json) | One normal reference (0298.JPG), 40 normal calibration, 863 reserve, 100 normal and 100 anomalous test boards. All 100 anomaly masks verified. Zero screened cross-partition duplicate groups. |
| [Normal-only calibration](configs/calibration.json) and [40 validation rows](reports/validation.csv) | Both methods flagged 2/40. CNN image/spatial/display maximum 0.656584 / 0.566681 / 0.649659. RGB 0.379134 / 0.298346 / 0.360743. |
| [Protocol](PROJECT_SPEC.md) and [freeze](configs/freeze.json) | The Git tag `foresight-v1-protocol` pins the detector, inputs, calibration and evaluator before held-out scoring. |
| [Early Edge/WASM parity](reports/browser-smoke.json) | Features were 1 × 128 × 48 × 48. Maximum absolute feature difference from Python was 0.00000477. |
| [Production browser check](reports/production-browser.json) | The saved end-to-end run exercised real inference in Edge. The synthetic scores matched Python within 0.00000008. Both identical scores and highlighted-pixel counts were zero. |
| [Final two-photo release check](reports/release-browser.json) | Edge 158.0.4370.45 loaded the exact model and WASM automatically, recovered from missing and incorrect model responses, and verified both uploaded-photo scores. |

Production verification included input errors, different dimensions, EXIF rotation, insufficient overlap, fresh and repeated runs, model hash rejection, reset and a 375 px layout. The red centroid for the known edit was (249.4, 116.7) inside its bounds on the original 320 × 160 image. All observed HTTP requests were same-origin asset GETs. In the 2 December production check, the first example took 4.52 s from click to result and a repeat took 2.17 s in single-threaded WASM. These measurements include both images and both methods. Browser and device performance will vary. The updated browser check verified the official mask on desktop and mobile and its removal after either photo was replaced.

## Publish the source through PyCharm

The source, tagged protocol and results are ready to share. Public hosting of the two-photo app still needs permission to distribute the frozen model. Original datasets, private artifacts, model weights and generated build folders are excluded from Git. [Licensing evidence and options](LICENSES.md)

1. Open the repository root in PyCharm, select branch `main`, and sign in to your GitHub account under **Settings → Version Control → GitHub**.
2. For a new repository select **Git → GitHub → Share Project on GitHub**. Set the repository name and visibility and choose **Share**. For an existing empty repository, use **Git → Manage Remotes → +**, name it `origin`, and enter your repository URL.
3. Choose **Git → Push** (`Ctrl+Shift+K`). Verify `main → origin/main`. Select **Push tags** and **All** to include the lightweight `foresight-v1-protocol` tag, then push. Keep the entire repository layout, including the root configuration, manifests, reports, frontend source and lockfile. [PyCharm GitHub instructions](https://www.jetbrains.com/help/pycharm/manage-projects-hosted-on-github.html) · [PyCharm tags](https://www.jetbrains.com/help/pycharm/use-tags-to-mark-specific-commits.html)

## Release the two-photo app on Netlify after model clearance

The browser automatically loads the model from the same site. A public build checks for the release asset at `frontend/model/resnet18-layer2.onnx` and verifies its frozen digest. A source checkout without it stops before producing a new release. Downloading the weights during a Netlify build would still redistribute the model to visitors. The local preview uses the previously verified export independently.

1. Obtain terms covering the intended public hosting and, for this workflow, inclusion of the export in your GitHub repository. Record the applicable terms and notices as specified in [the release notes](LICENSES.md). Only after that clearance, run the following from the repository root. These commands stage the exact eligible asset locally.

   ```powershell
   New-Item -ItemType Directory -Force frontend/model | Out-Null
   Copy-Item -LiteralPath artifacts/model/resnet18-layer2.onnx -Destination frontend/model/resnet18-layer2.onnx
   npm.cmd --prefix frontend run build
   git add -f -- frontend/model/resnet18-layer2.onnx
   ```

2. Commit the model and required notices in PyCharm, then push through **Git → Push**. In Netlify choose **Add new project → Import an existing project → GitHub**. Authorize the repository, select it, and choose production branch **main**.
3. Confirm **base directory** `frontend`, **build command** `npm run build`, **publish directory** `dist` (relative to the base, equivalent to repository path `frontend/dist`), and **Node** `24.19.0`. The root `netlify.toml` sets the build values. Select the production branch in Netlify. No API keys, additional environment variables, functions, Python or GPU are needed at the host. Select **Deploy** yourself. Open the deployed app and choose **Analyze pair**. Only the normal reference and test photograph are visitor inputs. [Configuration](netlify.toml) · [Netlify repository import](https://docs.netlify.com/start/quickstarts/deploy-from-repository/) · [Vite settings](https://docs.netlify.com/build/frameworks/framework-setup-guides/vite/)

The release command succeeded in an isolated **local** rehearsal using the exact export. The packaged assets, including the example annotation, matched the local production build byte for byte. The source-only release check stopped as intended when the asset was absent. Netlify itself has not been exercised.

## Reproduce locally

The existing Windows environment uses Python 3.13.14 and the pinned CUDA dependencies. On a compatible fresh machine create a Python 3.13 environment at `.venv` and install `requirements.txt`. The ONNX export requires the original weights. It also generates the synthetic fixtures. The web build requires neither the raw dataset nor a GPU.

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.export_model --download
```

For an independent data audit or reproduction, the preparation command verifies the upstream archive and pinned one-class split. Keep the committed calibration for the frozen run. The optional evaluation requires matching hashes and new, empty output locations. The original results remain under `reports/heldout/`.

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.prepare_dataset --download
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
& '.\.venv\Scripts\python.exe' -m scripts.evaluate --output artifacts/reproduction/results --cache artifacts/reproduction/maps
```

To verify the production UI independently, run the port 4173 local production preview in one terminal, then use the commands below in a second terminal. The first browser check exercises the full inspection workflow. The second targets automatic model loading and error recovery. Set `FORESIGHT_BROWSER` to a Chromium executable if Edge or Chrome is installed elsewhere.

```powershell
& '.\.venv\Scripts\python.exe' frontend/smoke/orientation.py
npm.cmd --prefix frontend run verify:production
npm.cmd --prefix frontend run verify:production -- --release-check
```

## Interview notes

- **What does the network learn?** A convolutional neural network applies the same learned filters across an image. ResNet18 is small enough for browser inference. Its stem and first two residual stages retain a 48 × 48 grid, with 128 numbers describing patterns around each cell. ReLU passes positive activations, batch normalization applies stored training statistics, and residual connections add the block input to a learned transformation. Freezing the ImageNet weights makes this a feature comparison with normal-only calibration.
- **How do two photos become one score?** Preserve aspect ratio on a 384 × 384 canvas. Exclude padding, then L2-normalize each feature vector. For unit vectors, ½‖t − r‖² equals 1 minus cosine similarity. Each query cell uses its smallest distance to a reference cell within one grid step, about eight input pixels. The RGB baseline uses the same candidates and mean absolute pixel difference over each 8 × 8 patch. High distances form the anomaly map. Average the largest 1% of valid scores to reduce dependence on a single extreme cell. A tiny defect can still be diluted.
- **Why separate calibration and display?** The 38th ascending score among 40 independent normal boards sets each image threshold. A strict greater-than rule handles ties. Normal cell quantiles set a separate red threshold (99.5th percentile) and display maximum (99.9th). Per-method fixed color scales keep heatmaps comparable across pairs. The map is projected back into the query's image coordinates. [Equations and numerical conventions](PROJECT_SPEC.md)
- **What do the metrics mean?** AUROC measures how often a defective board ranks above a normal one, with half credit for ties. Precision is the fraction of alarms that are defects, recall is the fraction of defects detected, and FPR is the fraction of normals flagged. Pooled pixel AP summarizes precision as recall increases across ranked valid pixels. A board can be flagged even when the strongest differences lie away from its annotated defect. The results report shows this on a bent-pin example. [Comparison and observed misses](reports/heldout/RESULTS.md)
- **Why did recall and AUROC tell different stories?** AUROC summarizes rankings across cutoffs. Recall uses one cutoff per method. On bent pin 001 the CNN barely crossed its own cutoff and RGB fell just below its own. Both flagged bent pin 002, yet substantial heat extended beyond the marked pin. Calibration on 40 normal examples produced a 5% false-alarm rate for each method there. The held-out rates were 11% and 3%. These examples explain the decisions. The causes of the score differences remain uncertain. [Representative cases](reports/heldout/RESULTS.md)
- **Why ONNX?** The exported graph contains only the network through layer2. ONNX Runtime Web executes it with WebAssembly in a browser worker. The browser computes matching, projections and location descriptions locally. The host only serves static files.

The project owner approved the protocol and reviews the findings. OpenAI Codex assisted with dataset investigation, implementation, experiments, browser tests and documentation. The archived manual-capture workflow stays outside the public project. The public spec records the design as frozen before evaluation. [Dataset provenance](docs/DATASET_RECOMMENDATION.md) · [Licenses](LICENSES.md)
