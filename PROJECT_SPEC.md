# Foresight v1 · experimental specification

**Question.** With one healthy PCB1 reference board, do frozen ResNet18 features distinguish normal from defective boards more effectively than direct RGB patch differences when both methods have the same spatial matching tolerance? Image-level AUROC is the primary metric. The reference is chosen before scoring. The network was pretrained on ImageNet. Foresight computes distances and calibrates thresholds on normal examples.

## Sample selection and ground truth

Use the official one-class CSV pinned in [protocol.json](configs/protocol.json). Verify the release and split checksums, decode every PCB1 image, verify anomalous mask dimensions and original positive class IDs, and retain original paths and hashes. Assign zero masks to official normal test images during evaluation. Keep all 200 official test originals. No test scores enter development. The public split does not identify individual physical boards.

Screen duplicates by hashing oriented RGB pixels and comparing 32 × 32 box-averaged grayscale copies. Join candidate pairs whose mean absolute thumbnail difference is at most 0.5 on the 0–255 scale and at least 95% of thumbnail differences are at most 2. Record connected groups. Exclude training members of test groups from selection. Order eligible training images by SHA-256 of the UTF-8 string `2026|<official image path>`. Select the first group representative as the reference and the next 40 distinct group representatives for validation. Other training images remain in reserve. This screen detects identical and very similar appearances within its stated tolerance. It cannot certify physical independence or catch every edited/rotated copy.

## Detector shared by Python and browser

1. Decode the still in displayed orientation to RGB. Scale the longer side to 384 and round each resized dimension to nearest integer, half up. Use pixel-center bilinear sampling, rounded once to 8-bit RGB. Center the result with padding RGB (124,116,104), assigning an odd extra pixel to the bottom or right. Record the original size and content rectangle. Use the approved ±1 search as the only alignment tolerance.
2. Split the canvas into a 48 × 48 grid of 8 × 8 cells. Require a cell's entire patch to lie inside its image content. A usable query cell also needs at least one eligible reference cell within one grid step horizontally and vertically. Compare only if the number of usable cells is at least 64 **and** at least half the larger of the two content-cell counts, rounding up. Otherwise report insufficient overlap. These checks test framing. CNN receptive fields near a valid boundary can still see adjacent neutral padding. Overlap alone cannot establish object identity.
3. **CNN.** Normalize RGB with ImageNet mean and standard deviation. Apply the frozen ResNet18 stem, layer1 and layer2 in evaluation mode. The output is 1 × 128 × 48 × 48 in NCHW layout. Normalize each local vector by its L2 norm when that norm exceeds 1e−8. Map smaller vectors to exactly zero. The cell score is the minimum of ½‖t̂ − r̂‖² over eligible neighbors. For unit vectors this is 1 minus cosine similarity. Two zeros score 0 and a zero versus a unit vector scores 0.5.
4. **RGB.** Use the same reference, grid, candidate set and valid cells. For candidate patch q and query patch p, compute Σ|RGB(p) − RGB(q)| / (8 × 8 × 3) across corresponding within-patch pixels and channels in [0,1]. Take the smallest candidate difference. Each method picks its own closest candidate.
5. **Image score.** Average the largest ceil(0.01 × N) valid native grid scores, with a minimum of one. A full 2,304-cell grid uses 24 values. Tiny changes may be diluted. Rejected comparisons have no score.
6. **Projection.** Treat grid values as cell-centered samples. Reverse the letterbox transform at destination pixel centers. Interpolate bilinearly with valid neighboring weights renormalized. Pixels whose containing cell is invalid remain excluded. CNN localization is approximate.

## Calibration and display

Calibrate each method independently using the same 40 normal training-partition queries. The image threshold is the 38th ascending image score, with a strict greater-than decision. At most two validation scores exceed it. Report the observed count. Validation FPR does not determine future FPR.

Pool valid native cell scores from those same 40 normals separately for each method. Use empirical nearest-rank quantiles, sorted index ceil(p × n) in one-based indexing. Highlight original-coordinate scores strictly above the 99.5th percentile. Use a fixed linear display scale from zero to the larger of the 99.9th percentile and 1e−8. Clip only display intensities. A local highlight and the overall image decision have independent thresholds. Describe the third of the image containing the most highlighted pixels. These settings are normal-only operating choices. [Calibrated values](configs/calibration.json)

## Held-out evaluation · requires explicit approval

Freeze code, inputs, manifest and calibration hashes before scoring. Score both methods on the same accepted comparisons. Report AUROC, precision, recall, false-positive rate and false-alarm count, pooled pixel AP and basic latency with device, timing boundaries and warm-up stated. Use continuous unclipped maps on a common **384 × 384** test canvas, intersected with the valid pixel mask. Apply the recorded transform to binary ground truth with nearest-neighbor resampling. Pool accepted pixels from both normal and anomalous images. Preserve reasons for any rejection, accepted counts out of 100 per class, accepted-only recall and detections out of all 100 anomalous images. Undefined metrics must be identified.

Save raw predictions, the comparison table, representative normal and successful examples, and observed failures and disagreements. Test labels/masks are for integrity and evaluation. The experiment supports conclusions for this board design and selected reference. Same-object before/after performance and arbitrary uploads remain unevaluated.

## Application and checkpoints

Checkpoint 1 delivers the data, two detectors, validation calibration and real browser feasibility tests. Checkpoint 2 follows approval and covers the held-out benchmark, the two-upload application and a local production build and preview. The browser will derive features from the actual uploaded reference, with score and location explanation computed on the device. PCB1 operating points are exploratory elsewhere. Scores measure deviation and carry no probability, causal or safety interpretation. The owner handles GitHub publication and Netlify deployment after local verification.
