# Benchmarks

The stored result files are in `runs/`. Commands for each table are in [REPRODUCE.md](REPRODUCE.md).

**Terms.** V50 is the magnitude where half the simulated objects are found; larger is fainter, so better. Magnitudes are in the TESS band (T) unless marked V. A find needs z ≥ 6.5 and steady brightness over the month. Intervals are 95% bootstraps over objects.

## Three never-seen fields

The main test. Sectors 6, 12 and 20 were not used to train the released world model (checkpoint `world_k1_tess-s013-c1-4.pt`, trained on Sectors 7, 18 and 19) and were opened only for this comparison. 1,000 simulated objects per field, magnitude 18.5 to 23, added to the raw images with a blur width that varies between objects and motion within each frame. Their orbits are drawn separately from the orbits the search templates come from. Every method is followed by the same shift-and-stack search. 40 catalogued objects lie on these fields.

| Method | V50 | Gain over PCA (95%) | V50 at 6.5σ | V50, known path, 5σ | Signal strength | False alarms at 6.5σ | Real found blind |
|---|---|---|---|---|---|---|---|
| **World model** | **21.16** | **+0.26** (0.225 to 0.295) | **21.01** | **21.43** | **×1.26** | 1 | **10** |
| World model + blind-spot refiner | 21.11 | +0.205 (0.17 to 0.245) | 21.00 | 21.40 | ×1.26 | 2 | 8 |
| Blind-spot denoiser | 20.93 | +0.025 (-0.005 to 0.06) | 20.83 | 21.24 | ×1.07 | 6 | 8 |
| PCA search | 20.91 | 0 | 20.75 | 21.17 | ×1.00 | 2 | 8 |
| Causal pixel model | 20.91 | 0.00 (-0.035 to 0.035) | 20.77 | 21.17 | ×0.98 | 1 | 7 |
| Causal pixel model + ring | 20.88 | -0.025 (-0.06 to 0.01) | 20.75 | 21.14 | ×0.98 | 0 | 8 |
| Running-template difference | 20.70 | -0.21 (-0.24 to -0.17) | 20.52 | 20.91 | ×0.81 | 0 | 7 |
| KBMOD-style | 19.05 | -1.86 (-2.13 to -1.69) | 19.51 | 19.76 | ×0.24 | 43 | 0 |

- **V50** sets each method's threshold so that its mirrored search leaves about 10 false alarms per field.
- **Signal strength** is the median, over bright simulated objects, of the stacked signal-to-noise along the true path relative to PCA.
- **Running-template difference** subtracts a moving average per pixel and nothing else.
- **KBMOD-style** is our implementation of the KBMOD recipe ([Whidden et al. 2019](https://arxiv.org/abs/1901.02492)): static-median difference images, likelihood shift-and-stack and sigma-G clipping. It is not the KBMOD package.
- **Blind-spot denoiser** follows [Laine et al. 2019](https://arxiv.org/abs/1901.10277) and was trained self-supervised on Sectors 8, 17 and 21.
- **Causal pixel model** follows the idea of [unpopular](https://arxiv.org/abs/2106.15063).

![Depth reached by each method](figures/depth.png)

![Percentage found on each field](figures/per_field.png)

![Real catalogued objects: signal-to-noise with the world model against PCA](figures/real_objects.png)

## Earlier two-field test

600 simulated objects per field, magnitude 18.5 to 22.5. Each model was trained with its test field left out, for 1,000 steps, one seed. These two fields were also used to develop the training method; the three-field test above is the independent one.

| | Sector 13 (crowded) | Sector 18 | Both |
|---|---|---|---|
| V50 at 6.5σ, PCA | 19.905 | 20.905 | 20.41 |
| V50 at 6.5σ, world model | **20.315** | **21.09** | **20.71** |
| Gain at 6.5σ | +0.41 (0.31 to 0.52) | +0.19 (0.14 to 0.26) | +0.30 (0.25 to 0.38) |
| Gain at equal false alarms | +0.34 (0.26 to 0.44) | +0.21 (0.15 to 0.28) | +0.28 (0.22 to 0.34) |
| Gain when the path is known, 5σ | +0.37 (0.29 to 0.48) | +0.15 (0.09 to 0.21) | +0.27 (0.20 to 0.32) |
| False alarms at 6.5σ, PCA / model | 0 / 0 | 1 / 0 | 1 / 0 |

A second, larger draw made for the explorer agrees. With 2,800 new objects per field (T 18.5 to 21.9), the model found 1,453 against 1,140 for PCA in Sector 13, and 2,107 against 1,914 in Sector 18.

### Would a better simple filter do the same?

No. The best of 17 background and PCA settings gains 0.048 mag in Sector 18 and nothing in Sector 13.

### Real objects

Blind detections that match a catalogued object in position (8 pixels) and motion.

| Object | V | PCA | World model | Field used in training? |
|---|---|---|---|---|
| 1995 SM55 | 20.3 | 19.2σ | 23.1σ | no |
| 2002 VR128 | 21.2 | 10.9σ | 12.7σ | no |
| 2003 VS2 | 19.6 | 34.0σ | 40.8σ | yes |
| 19521 Chaos | 20.8 | 10.0σ | 13.3σ | yes |
| 2010 WD81 | 21.1 | 9.2σ | 10.9σ | yes |
| 2018 RW137 | 21.4 | 7.8σ | 10.1σ | yes |

Rows marked "yes" are from Sector 19, which the model trained on. They show that it keeps real objects, not that it generalises.

One steady signal in Sector 18 matches no known distant object: z 7.15, about T 21.4, RA 54.0034, Dec +32.0310 on 2019-11-15. It is a **candidate, not a discovery**. It needs other images.

## PCA search against earlier methods

400 objects per field, four development fields together. All rows use the same search and differ only in how noise is handled.

| Noise handling | V50 at 6.5σ | V50, known path, 5σ | False alarms | PCA is deeper by |
|---|---|---|---|---|
| Weighting only | 20.54 | 20.83 | 2 | 0.17 (0.11 to 0.21) |
| Stage 1 H-Net | 20.59 | 20.89 | 3 | 0.11 (0.05 to 0.17) |
| H-Net, then PCA | 20.68 | 21.10 | 3 | 0.02 (-0.02 to 0.05) |
| **PCA** | **20.70** | **21.13** | 3 | |

The H-Net does worse than PCA, which needs no training, and adds nothing on top of it.

On the frozen test field (Sector 19, camera 1, CCD 4) the PCA search reached V50 20.82 blind and 21.27 on known paths, with no false alarms. **The first frozen run failed:** a sign error put the Earth on the wrong side of the Sun. The numbers here are from the repaired second run, which was no longer blind. The full account is in [PREREG_SEARCH_V3_2026-12-20.md](PREREG_SEARCH_V3_2026-12-20.md).
