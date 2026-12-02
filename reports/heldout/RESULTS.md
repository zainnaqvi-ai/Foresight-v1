# Frozen evaluation · VisA PCB1

On 27 November 2026, the frozen CNN achieved **0.8080 image AUROC** and RGB achieved **0.7934**, a modest difference of **0.0146 (1.46 percentage points)** on these 200 boards. Statistical significance has not been established. The CNN flagged four times as many defects at the respective frozen thresholds (36 vs 9), with eight more false alarms (11 vs 3). Both methods missed most defects.

| Method | Image AUROC ↑ | Precision | Recall | FPR | TP / FN | FP / TN | Pooled pixel AP ↑ | Median query time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen ResNet18 layer2 | 0.8080 | 76.6% | 36% | 11% | 36 / 64 | 11 / 89 | 0.03148 | 68.6 ms |
| RGB patch differences | 0.7934 | 75.0% | 9% | 3% | 9 / 91 | 3 / 97 | 0.02266 | 47.7 ms |

**Coverage was 200/200.** Both methods accepted 100/100 normal and 100/100 anomalous images. Rejections were zero in each class. Recall among comparable anomalies therefore equals detections out of all 100 official anomalies. Precision reflects this balanced test cohort. The CNN alone flagged 30 defective boards, RGB alone flagged three, both flagged six and both missed 61.

**Localization was weak for both methods.** Of the 22,118,400 comparable pixels, 104,857 (0.474%) were annotated positive. Pixel AP pools continuous, unclipped scores across both classes on the valid part of the 384 × 384 canvas. It uses nearest-neighbor binary ground truth and groups tied scores. The AP values and examples show why a correct image alarm can still give an imprecise location.

**Timing** covers a cached-reference query after one warm-up per method. It includes CNN feature extraction on an NVIDIA RTX 3000 Ada Generation Laptop GPU or RGB patch creation on CPU, followed by matching and aggregation on CPU. Both exclude shared decoding, geometry, disk I/O and display. The CNN timer includes copying its features to CPU. Measurements used Windows 11 and PyTorch 2.9.1+cu128. Browser timings measure a different, two-image workflow.

## What the examples show

![Five frozen cases with the test image, ground truth, CNN heatmap and RGB heatmap](examples.png)

Rows follow the predeclared first-eligible-by-image-ID rule. Red on the ground-truth image marks supplied defect pixels. Each method's heatmap goes from blue (low) through yellow to red (high) on its own fixed calibration scale. Gray boundary strips are outside the valid comparison area.

- Normal **0011** fell below both thresholds. Normal **0013** raised a CNN false alarm, with strong responses along the board's outline.
- Anomalies **000**, **001** and **002** all carry the authors' label *bent*. Both methods missed 000, only the CNN flagged 001, and both flagged 002. The mask on 002 covers a small pin region, while both heatmaps also respond across the board.
- Among 46 images labeled only *melt*, the CNN missed 31 and RGB missed 43. Among 17 labeled only *missing*, the CNN missed 11 and RGB missed 15. These counts use the original archive's `pcb1/image_anno.csv` and saved predictions. They describe observed misses without assigning a cause to the scores.

**Reading the built-in demo.** The ground-truth mask for 002 covers 130 pixels at the displayed 384 × 293 resolution. Of the CNN’s 10,642 red pixels, 75 overlap the marked pin. Of RGB’s 1,844 red pixels, none overlap it. These are descriptive counts for this example at the frozen spatial thresholds. The pooled pixel AP above uses continuous scores across all accepted images. The example was selected from boards flagged by both methods.

**Orientation sensitivity.** The pins point up on reference 0298 and down on query 002. Matching within one neighboring grid cell allows about eight input pixels of displacement and cannot register this half-turn. Rotation is a plausible contributor to the broad highlights. Its individual effect was not measured.

Photographs and masks by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, VisA (2022). The figure resizes photos and overlays masks and computed heatmaps. Visual derivatives are shared under CC BY 4.0. [Dataset](https://registry.opendata.aws/visa/) · [License](https://creativecommons.org/licenses/by/4.0/)

## Interpretation and evidence

**Observed operating-point differences.** Both methods raised two alarms among the 40 calibration normals (5%). Among 100 different held-out normal boards their false-positive rates were 11% and 3%. The validation rate described those 40 scores and did not guarantee a future rate. On bent example 001 the CNN scored 0.657575 against its 0.656584 cutoff. RGB scored 0.374390 against its 0.379134 cutoff. The CNN cleared its cutoff by 0.000991. RGB fell short of its own by 0.004744. On bent example 000 both fell below threshold. On normal 0013 the CNN scored 0.718007 and RGB 0.339642. The heatmaps show high responses around the outline on this normal board. The two methods have different score scales, so interpret each score against its own threshold.

**Plausible explanations.** A CNN cell responds to patterns in a neighborhood larger than an 8 × 8 RGB patch. Small shifts in outlines, pins or reflections could therefore affect multiple learned features. RGB averages direct pixel differences across the patch and selects the closest nearby reference patch, which can dilute a narrow change. Both methods search the same neighboring cells and average their highest 1% of scores, so a small annotated pin can compete with larger, ordinary board-to-board differences. The broad response on 002 and the false alarm on 0013 are consistent with these explanations. The saved maps cannot establish which visual factor caused a score or how much of the recall difference came from thresholds versus representations.

**Scope.** The experiment used one reference board per comparison, with thresholds calibrated on 40 separate normal boards. Both methods used the same split, search tolerance, geometry and valid pixels. The public split does not establish physical board identity. Reference sensitivity, other board designs, arbitrary photographs and industrial inspection performance remain unverified.

The approval freeze is Git tag `foresight-v1-protocol` at `b6de216e1ffb30fd1fa5c5037737151d8434e041`. One held-out run generated these results with the frozen values. The example renderer reads cached maps. [Freeze and hashes](../../configs/freeze.json) · [Calibration](../../configs/calibration.json) · [All 200 predictions](predictions.csv) · [Unrounded comparison](metrics.csv) · [Machine-readable coverage and timing](summary.json)
