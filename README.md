# RETINA

[**Launch the interactive demo**](https://jawadhillani.github.io/RETINA/) · [Results](#finding) · [Reproduce the study](#reproduce)

**Can an autoencoder improve whole-frame reconstruction while making a small road sign harder to locate?**

[Open the offline viewer](demo/index.html) in Chrome after extracting the archive. No server, camera permission or model download is required for playback. The divider separates the source and selected reconstruction. The crops show both losses simultaneously. The opening sign frame (drive 0005, frame 36) was selected to illustrate a standard miss and a detail-weighted hit. Scrub or play the full excerpt to see the failures.

![Comparison at frame 36](preview.jpg)

## Reading the timeline

Each column represents a frame. Ivory marks a standard-model hit and orange marks a detail-weighted hit. Dark cells are misses. Use **Next disagreement** to cycle through frames where only one model located the target. Drag the divider over the footage or scrub the two rows together. When keyboard focus is on the page, Space toggles playback and the left and right arrows step through frames.

## Finding

At 16× latent reduction, on the 40-frame sign track, standard training achieved higher full-frame PSNR in every paired run. Detail weighting located the sign more frequently in every run. Even the better probe rate was only 27.5%. The source scored 40/40. A location hit says nothing about whether the sign's meaning can be read.

| Seed | Standard PSNR | Detail PSNR | Standard hits | Detail hits |
|---|---:|---:|---:|---:|
| 7 | 23.280 | 23.163 | 6 | 13 |
| 23 | 23.294 | 23.029 | 6 | 10 |
| 41 | 23.264 | 23.040 | 8 | 10 |
| Mean | 23.279 | 23.077 | 16.67% | 27.50% |

At 8× the two metrics agreed on this sign. Detail weighting improved PSNR from 25.645 to 25.846 dB and localization from 22.50% to 31.67%. The signal lamp gave a weaker result. At 16× localization went from 65.97% to 67.36% against 46/48 on source. At 8×, changing the center tolerance from a third to a quarter of the target width reversed the small lamp advantage. For the 16× sign, hit rates were unchanged across tolerances 1/4, 1/3 and 1/2.

## Design

- KITTI raw, 2011-09-26, synced rectified left RGB camera, 10 Hz. Resize to 768 × 232 with area interpolation. Training uses frames 0–47 of drives 0002, 0009, 0011 and 0013. Test uses drive 0001 frames 60–107 (signal lamp) and drive 0005 frames 8–47 (warning sign). Frames 0–7 from 0005 are loaded but excluded from scoring and replay. No patch overlaps a split boundary.
- The two test excerpts were selected visually for target visibility. Each has one approximate track, created for this study using keyframes, interpolation and visual checks. Source color peaks assisted lamp annotation, which favors the color probe. These are exploratory annotations. No official KITTI sign labels were used. There is no separate validation set. The final training step is always used. No repeated camera frame hashes were found across the six inputs. Nearby routes and similar scenery remain possible.
- A shared MLP maps co-located patches spanning 2 frames × 4 × 4 pixels × 3 channels through 96 → 64 → k → 64 → 96, with SiLU after the two hidden layers. Blocks and frame pairs are non-overlapping. k equals 12 or 6. The model has 14,060 or 13,286 trainable parameters respectively. The ratio 96/k counts scalars. The latent is floating-point, with no quantization or entropy coding. This is a reconstruction pilot, not a video generator or a bitrate benchmark.
- Standard loss is MSE. Detail loss weights pixel MSE by 1 + 8 times RGB range + 6 times the sum of absolute horizontal and vertical differences of channel means inside a patch. Normalize by total weight. This targets color and contrast without object labels.
- Seeds 7, 23 and 41. Matched initial weights and minibatches for both losses. Each run uses 1,500 AdamW steps of 1,024 random paired patches, cosine learning rate 0.002 to 0.0002. CPU training with four PyTorch threads. Framewise MSE controls use 48 → 64 → k/2 → 64 → 48 and see the same individual patches. They have 7,094 or 6,707 parameters. The control comparison confounds temporal context and capacity.
- Reconstructions are clamped and rounded to 8-bit RGB. Compute PSNR using pooled frame MSE or equal-weight mean of per-frame target-square MSE. Temporal error is mean absolute error in consecutive frame differences, including pair boundaries. The interface averages per-run metrics across seeds. WebP strips store the evaluated seed 7 outputs losslessly and are decoded and checked during export.
- Both probes find one peak in a fixed search window per clip, without access to the moving box. Sign search uses normalized correlation with red triangle outlines of five widths. Lamp search uses a smoothed warm-color peak. A hit is within one third of the annotated width. No negative frames, confidence rejection, state recognition or false-positive estimate. The two tracks are correlated video observations. Three training seeds measure optimization variation, not scene diversity. Neither the absolute hit rates nor the difference establish driving safety.
- A stronger follow-up would fix these choices on a validation split, test many independently annotated tracks and negatives with a frozen detector, and measure rate–distortion with quantized latents.

## Reproduce

Use Python 3.13 and curl. Tested on Apple Silicon. Package versions are recorded in requirements.txt. Run from this directory. The supplied weights let you skip train.py for joint evaluation. control.py retrains the six controls. For a fresh run on different hardware, move the supplied WebP strips aside first as evaluate.py checks existing files for pixel equality.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py 2:0:48 9:0:48 11:0:48 13:0:48 1:60:48 5:0:48
shasum -a 256 -c frames.sha256
python train.py
python evaluate.py
python control.py
python audit.py
```

[Joint scores](demo/scores.csv) · [Per-frame joint predictions and tracks](demo/frames.csv) · [Framewise scores](demo/control.csv). The audit checks the split, unique source hashes, packing round trip and localization counts. Weights and joint loss snapshots are in weights/.

## Attribution

A. Geiger, P. Lenz, C. Stiller and R. Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php) and [dataset terms](https://www.cvlibs.net/datasets/kitti/). KITTI footage and its derivatives, including resized, cropped and reconstructed imagery, are provided under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Noncommercial research use. DM Sans license in demo/dmsans-license.txt.
