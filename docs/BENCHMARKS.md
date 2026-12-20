# Benchmarks

The stored result files are in `runs/`. Commands for each table are in [REPRODUCE.md](REPRODUCE.md).

**Terms.** V50 is the magnitude where half the simulated objects are found; larger is fainter, so better. Magnitudes are in the TESS band (T) unless marked V. A find needs z ≥ 6.5 and steady brightness over the month. Intervals are 95% bootstraps over objects.

## World model against PCA

600 simulated objects per field, magnitude 18.5 to 22.5, added to the raw images. Same objects and same orbit templates for both methods. Each model was trained with its test field left out, for 1,000 steps, one seed.

| | Sector 13 (crowded) | Sector 18 | Both |
|---|---|---|---|
| V50 at 6.5σ, PCA | 19.905 | 20.905 | 20.41 |
| V50 at 6.5σ, world model | **20.315** | **21.09** | **20.71** |
| Gain at 6.5σ | +0.41 (0.31 to 0.52) | +0.19 (0.14 to 0.26) | +0.30 (0.25 to 0.38) |
| Gain at equal false alarms | +0.34 (0.26 to 0.44) | +0.21 (0.15 to 0.28) | +0.28 (0.22 to 0.34) |
| Gain when the path is known, 5σ | +0.37 (0.29 to 0.48) | +0.15 (0.09 to 0.21) | +0.27 (0.20 to 0.32) |
| False alarms at 6.5σ, PCA / model | 0 / 0 | 1 / 0 | 1 / 0 |

"Equal false alarms" sets each method's threshold so that its mirrored search leaves about 10 per field, which is the fairest comparison.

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

Rows marked "yes" are from Sector 19, which the model trained on. They show that it keeps real objects, not that it generalises. In the explorer's separate draw of orbit templates the first two score 23.9σ and 11.9σ, and 1994 TB (V 21.8, Sector 18) comes in at 6.7σ against 6.3σ for PCA. The explorer lists 13 real objects in all.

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

## Against published searches

| Search | Reported depth | Same images as ours? |
|---|---|---|
| [Han et al. 2026](https://arxiv.org/abs/2611.18452) | V50 = 21.57 in V, real known objects, one sector, blind, before quality cuts, S/N ≥ 7.95 | no |
| Faintline, Sector 18 | about 21.7 in V | |
| Faintline, Sector 13 (crowded) | about 20.9 in V | |

Our V values add 0.58 to 0.65 for the typical colour of these objects. **This is a rough placement, not a win:** the fields, the test objects and the thresholds differ. We found no published V50 for crowded fields alone.

## Limits

- **The two test fields are not fully fresh.** They never gave the model gradients, but their scores showed which fixes worked. A frozen run on a field never used here is the next real test.
- **One seed, 1,000 steps.** The spread between training runs is not known.
- **Mostly simulated objects.** They use real noise and real orbits but an idealised blur shape.
- **Only distant objects.** Orbits closer than 28 AU move too fast for these templates and are missed.
