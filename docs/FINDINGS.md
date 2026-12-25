# Findings and corrections

> This is the raw research log. Rows 1 to 23 are about earlier code that is not in this repository, so some file names no longer exist.
> For the current results read [BENCHMARKS.md](BENCHMARKS.md).

Corrections to the earlier write-up and claims that still need a check. Each row says where the
claim came from and what the code actually shows.

| # | Claim in the earlier write-up | What the code shows | Status |
|---|---|---|---|
| 1 | Gate C "rejects unphysical prograde tracks near opposition." | `deep_robust_hunt.py` sets `is_retrograde = dlon < 0` and does not `continue`. It tags only. The "Rejected (prograde)" rows in the verification table were manual calls. | **Corrected.** Gate C is a tag. |
| 2 | Gate A (glare) "dropped 9–79 frames per CCD." | Matches the code: `good` mask uses `fmad < 3 × median` plus two other conditions. | Holds in code. Counts come from the run, not re-run here. |
| 3 | Gate B "kills smooth glare ramps." | Code requires centre ≥ 1.5σ, ≥3 positive quarters, min quarter ≥ −0.5. Holds in code. | Holds in code. Effect on real TNOs not re-measured. |
| 4 | "22 survivors, 18 matched, 4 uncatalogued, 1 retrograde candidate." | Numbers are from `runs/deep_robust_hunt_v2.json`. Not re-computed here. | Unverified here. |
| 5 | "Checkpoint still lives only on the Kaggle session." | Copy is now in `runs/ckpt_s1_best.pt` and matches the manifest. | **Resolved**, copied from the account's kernel output. |
| 6 | Stage 3 AUC 0.9873 "trained on synthetic faint positives; final weights not saved." | `train_ch_tess_v4.py` saves only `ckpt_s1_best.pt`. The vetter is not in the checkpoint. | Holds. Not reproducible from artefacts. |
| 7 | Retrograde candidate `tess-s019-c1-4` 89.73833, +36.24058 (2019-12-11) is "unverified." | Still unverified. The one-star near-pass (G = 15.01) and masked gap are open. | Open. Next step: ZTF stack and Gaia track check. |

## Other issues found while reading the code

- `deep_robust_hunt.py` applies the `|white| > 4.5` clip twice (once in the scan, once inside
  `whiten_cube`). Harmless, but the clean port keeps only one.
- `train_ch_tess_v4.py` loads the checkpoint with `weights_only=False`. The clean `checkpoint.py` uses
  `weights_only=True`, and the checkpoint loads that way.
- Several legacy scripts duplicate the same functions (`mag_to_flux`, `make_psf`, `whiten_cube`,
  `kepler_ra_dec`) and import each other through `sys.path` edits. The clean package keeps one copy of each.
- `runs/` holds result JSON from several hunt versions (`deep_robust_hunt.json`, `_v2`, `wide_hunt_5ccds.json`,
  `curved_blind_v2.json`). Their config is not stored in the file. Future results must store config (see EXPERIMENTS.md).

## Benchmark audit (2026-12-20, from runs/ artifacts)

| # | Claim | What the artifacts show | Status |
|---|---|---|---|
| 8 | Stage 1 mean real-TNO SNR 6.82 -> 8.61 (+26%) | Mean is driven by one object: 84922 (2003 VS2) 16.74 -> 29.12 accounts for ~87% of the summed gain. Median over the 8 objects falls 6.26 -> 6.00. Three objects drop (143991, 717021, 2003 UP292). | Reported mean is misleading. Report median and per-object deltas. |
| 9 | Stage 1 checkpoint step 9500 is "best" | Chosen on the held-out test CCD (s019-c1-4) by real-TNO mean SNR, the same metric reported. Selection is on the test set. | Optimistic. Needs a pre-registered step and a fresh held-out CCD. |
| 10 | "8/8 known objects recovered" | **Corrected.** 6 TNOs + 2 asteroids, SNR >= 5, stacked at their known JPL positions. This is targeted recovery, a different test from the Stage 1 eval (5 of 8 TNOs at SNR >= 4.5). An earlier version of this row wrongly guessed a ~1.5 threshold. | Holds as targeted recovery, not as blind detection. |
| 11 | Flux preservation | `flux_pres` drifts to 1.05-1.08 under Stage 1 (1.00 at baseline). The H-Net scales the flux by about 6%. | Not corrected or reported. Must be calibrated or disclosed. |
| 12 | Recall at V=21.6 vs Te Han et al. (50%) | `recall_216` peaks at 0.42 (step 13500) and is 0.32 at the chosen step 9500. | Below the 50% reference. Not comparable yet (different injection set), but the ring target is not met on these numbers. |
| 13 | Blind sweep mean z 2.23 -> 6.59 ("7/7 improved") | All 7 TNOs do improve (true), but the mean is dominated by 84922 (8.15 -> 24.55). Median z goes 1.12 -> 3.72. Top-40 recoveries go 1 -> 2 only. | Real improvement in the background noise (bg_mad 2.46 -> 1.05). Detection count barely moved. |
| 14 | Gates v2 cut survivors 82 -> 22 | **Corrected.** The 76 -> 18 fall in "known" matches is not evidence of lost real objects, because those matches are chance (row 17). The direct evidence is row 18. | Superseded by rows 17 and 18. |
| 15 | Stage 3 vetter: JEPA faint AUC 0.9873 vs CNN 0.9752 | Each number is from a different step: JEPA's best (11500) and CNN's best (11250) on the same test CCD. At the final step (12000): JEPA 0.9857 vs CNN 0.9684 on faint, 0.993 vs 0.985 on all. | Optimistic selection. Use the final step and report both. Weights not saved. |
| 16 | Stage 1 eval is one run | One seed, 16k steps, test-set checkpoint choice. No confidence intervals. The 8 real objects are too few for a stable mean. | Need >= 3 seeds and injection-based statistics. |

### Redo plan (proposed, not yet run)

1. Pre-register: fix the checkpoint step, the threshold for "recovered", and the injection magnitudes before running.
2. Completeness test: inject synthetic TNOs at V = 19-23 into a held-out CCD. Run classical, classical + gates v2, and H-Net + gates v2. Report recall vs V and false positives per CCD.
3. Baselines: classical median/PCA (k = 1..8), temporal median, the H-Net, and the Te Han et al. number on matched injections. For the Stage 3 kill criterion, add a ResNet vetter (the ring card names it; only a 3D-CNN has been run).
4. Seeds and intervals: at least 3 seeds; bootstrap CIs over injections, not over the 8 real objects.
5. Report median and per-object deltas alongside means.
6. Flux calibration fixed or disclosed.

## Diagnosis (2026-12-20, measured on the live session)

| # | Question | Result |
|---|---|---|
| 17 | Does a "known object" match mean anything? | No. Rule: any MPC object within 7.2', no brightness or motion check. Random positions match 78.4% of the time (n=500); v2 survivors match 86% (19/22 in this rerun, 18/22 originally). Requiring V < 22 and motion within 25%, 0 of 22 v2 survivors and 0 of the 21 stored v1 survivors match. Main-belt asteroids here move ~3 px/frame; the search covers 0.18-0.46. |
| 18 | Did the hunts find the real TNOs? | v1 found 19521 Chaos (0.3 px from the JPL track). v2 lost it, and no v2 survivor lies within 59 px of any known TNO track. Only 21 of v1's 82 survivors were stored. |
| 19 | Does the H-Net beat a trivial baseline? | No. Untrained inverse-variance weighting per frame and 16x16 tile equals it: V50 20.56 vs 20.53 (36 bins), 20.74 vs 20.73 (126 bins). Paired efficiency difference -0.004, 95% CI [-0.008, +0.002]. Consistent with the training log: residual noise fell only 0.16% at the chosen step. |
| 20 | Is there motion smear? | Yes. 7-frame bins are summed without shifting. 2-frame bins gain 0.36 mag (identity) and 0.2 mag (weighted). |
| 21 | How far from the noise limit? | White-noise limit V=22.06 at 5 sigma. Classical 19.93. Best so far 20.74 (no learning). Null scatter is 2.1x the expected value (classical) and 1.6x (weighted), so noise is strongly correlated. |
| 22 | What does masking cost? | 47% of pixels of `s019-c1-4` are masked. |
| 23 | Were training and evaluation realistic? | No. Stage 1 evaluation injected speeds up to 0.07 px/frame; the slow TNOs move 0.22-0.41. Stage 3 negatives are static residual peaks, not survivors of the search, so its AUC does not measure false positives of the hunt. |

Consequence: the "uncatalogued" label carries no information, so the retrograde candidate has no support beyond
its own signal. V50 values are for known tracks; a blind search needs a higher threshold (7 sigma: 20.39).

## Goal (status: rows 25-27)

Blind-recover every slow known TNO with V <= 21.3 in `s019-c1-4` (VS2, Chaos, WD81), and reach V50 >= 21.0 at
5 sigma, at a false-alarm rate measured on time-scrambled cubes. A learned model is kept only if it beats
inverse-variance weighting by >= 0.2 mag on CCDs not used for training or selection.

## Search v3 (2026-12-20)

Protocol and deviation log: `docs/PREREG_SEARCH_V3_2026-12-20.md`. Data: `runs/search_v3/`.

| # | Question | Result |
|---|---|---|
| 24 | Was the legacy catalogue matching right? | No. `earth_helio_ecl` returned the Sun's position as seen from Earth (sign flipped), so predicted MPC positions were wrong by up to about 3 degrees for TNOs. Every legacy "known" or "uncatalogued" label is void, including the match rates in row 17. JPL Horizons tracks were not affected. Fixed and tested against astropy; catalogue TNOs now land 3-5 px from JPL (two-body propagation over about 6 years). |
| 25 | Did the frozen held-out run pass? | No. The same sign bug made the forward grid prograde: 0 of 3 targets. The mirrored control held all three as its top hits. |
| 26 | Does the repaired search meet the goal on `s019-c1-4`? | Yes, all three criteria, but this second run was not blind (see the deviation log). VS2 z=34.7, Chaos 12.0, WD81 (V=21.27) 9.2; known-track V50 21.27 at 5 sigma; 0 false alarms at z>=6.5. 2018 RW137 (V=21.53) was also found, z=7.3. |
| 27 | Blind depth? | V50 at z>=6.5: 20.82 on `s019-c1-4`; 19.88-21.00 on the development CCDs (worst: `s013-c1-4`, the most crowded). The 21.0 mark is met for known tracks, not for the blind search. |
| 28 | Independent real recoveries? | Yes. On the development CCDs, tuned on injections only: 1995 SM55 (z=19.6), 2002 VR128 (10.2), 2007 XV50 (10.3). Matches need position within 8 px and velocity within 0.04 px/2h; chance rate <= 0.0003 per detection. |
| 29 | Does the H-Net help? | No. Removing 10 shared temporal modes per 64-px tile (PCA, no training) beats it by 0.105 mag over the development CCDs (95% CI 0.049 to 0.168). Adding the H-Net on top of PCA changes nothing (0.015 mag, CI -0.018 to 0.048, in favour of PCA alone). This CCD was also used to select the H-Net checkpoint, and it still lost there. |
| 30 | What gave the gains? | PCA over inverse-variance weighting alone: 0.17 mag (CI 0.11 to 0.205) on the development CCDs, 0.22 on `s019-c1-4`. |
| 31 | Unmatched detections? | Five at z>=6.5 (6.5-7.9) match nothing in the 1.6M-object MPC catalogue at the right speed. The mirrored search gives 3 false alarms over the same five CCDs, the highest at z=6.76, so the three on `s019-c1-4` (6.5-6.75) look like noise. Two on `s019-c1-3` stand above it: (54, 263), z=7.9, RA 63.6367 Dec +28.7041; and (1389, 1997), z=7.6, RA 70.0405 Dec +39.675 (2019-12-11 02:08), though its signal is weak in the last quarter. Candidates to check, not discoveries. |
| 32 | The old retrograde candidate (89.7383, +36.2406)? | Not supported. Nothing above z=5 within 12 px with the primary arm. |
| 33 | What is missed? | Objects faster than the 28-80 AU grid (2016 ND21, 2014 UT114, 2006 SX368 and others), and 2003 YO179 (z=6.4) and 2003 UP292 (6.1), just under the threshold. |

RING R3 relocked: PCA-10 + inverse-variance weighting + per-frame orbit stacking recovers 7 known distant objects blind.
RING R6 Stage 1 REFUTED: the H-Net adds nothing over PCA-10 (rows 29-30). Stage 3 is untested on real search output.

## Telescope world model (2026-12-20)

Code: `src/faintline/models/world`, `scripts/train_world_model.py`. Data and checkpoints: `runs/world/`. One model per
held-out CCD, 381k parameters, no JEPA term, 1000 steps, one seed. "PCA" is the search v3 pipeline with `mad_floor=0.06`.

| # | Question | Result |
|---|---|---|
| 34 | Does it beat PCA in a blind search on a CCD it never trained on? | Yes. At matched false alarms (about 10 per CCD): +0.34 mag on `s013-c1-4` (95% CI 0.255 to 0.435), +0.21 on `s018-c1-4` (0.145 to 0.28). At z>=6.5 the blind V50 goes 19.91 -> 20.32 and 20.91 -> 21.09, with 0 false alarms against 0 and 1. |
| 35 | Do real objects gain too? | Yes, the two known ones on `s018-c1-4`: 1995 SM55 z 19.2 -> 23.1, 2002 VR128 10.9 -> 12.7. |
| 36 | Why did earlier versions fail? | (a) A fixed clip in the loss could be gamed. (b) The noise estimate could see the object. (c) The scale of the weights drifted before the 5 sigma clip. (d) Training objects were added after background removal. Fixing (d) gave the jump: that step and PCA leave only about 53% of an object's light, and the model had never been charged for it. With the fix about 67-70% survives. |
| 37 | Would a better simple filter do the same? | No. The best of 17 filter and PCA settings gains 0.055 mag on `s007-c1-4`, 0.026 on `s019-c1-3`, 0.048 on `s018-c1-4` and nothing on `s013-c1-4`, where the current setting is already the best. |
| 38 | Was the earlier ceiling right? | No. The 0.09 mag limit quoted for `s018` counted leftover noise only and ignored the lost light. |
| 39 | Can known asteroids be masked? | Not with two-body propagation: typical miss 16-27 px. Slow distant objects are within 3-7 px. |
| 40 | Unmatched detection | `s018-c1-4` (1141, 1145), z=7.15 (PCA 6.7), V about 21.4, RA 54.0034 Dec +32.031 at 2019-11-15 07:38, steady over all four quarters, no match in the MPC distant-object list. Candidate, not a discovery. |

Limits: the two held-out CCDs never gave gradients, but their scores guided the design fixes, so a never-used CCD is still
needed. One seed. The known objects are few.

RING R6 world model: beats the R3 baseline by 0.275 mag at matched false alarms on two CCDs left out of training (rows 34-37).
Not locked: those CCDs guided the fixes, so R4 still needs one frozen run on a never-used CCD.

## Counterfactual models (2026-12-25)

| # | Question | What happened |
|---|---|---|
| 41 | Does predicting each pixel from witness pixels alone beat PCA? | Not as first written: per-object strength 0.50 of PCA on validation `19/1/4`. A shared-state regression cannot follow drift that belongs to one pixel. |
| 42 | What fixed it? | A clipped running mean after the regression and 128 px tiles: 1.03. Also tried on the same field (strength): 256 px tiles 0.88, running mean before 0.75-0.85, 48 states 0.84, narrow window 0.81, interleaved folds 0.97, PCA with 2 or 4 modes 0.81-0.83. |
| 43 | Does the blind-spot network add to the analytic model? | A little in strength, nothing reliable in depth. On development fields `13/1/4` and `5/1/3` at equal false alarms: analytic +0.10 mag over PCA, with network +0.005 (20 mirrored detections at 6.5 sigma against 0 for PCA). |
| 44 | Why is it behind the released world model (+0.33 on the same two)? | The released model was trained on the stacked signal with objects added to raw images; the new one only on single-pixel likelihood. |
| 45 | Does adding the maps of several models help? | No sum beat the released model alone on the development fields (+0.275 to +0.285 against +0.33). |
| 46 | Does a CNN track verifier help? | No. AUC 0.985 against 0.92 for z on a training field, but 0.115 mag shallower on the first unseen field: a few mirrored tracks get very high scores, which raises the threshold. |
| 47 | Does a refiner on the released model help? | Trained through the search for 400 steps (about 5 minutes) on three CCDs. See the sealed-field table in BENCHMARKS.md. |
| 48 | Is the released world model ahead on three never-seen fields? | Yes. +0.26 mag over PCA (0.225 to 0.295) on Sectors 6, 12 and 20, 10 against 8 real objects. KBMOD-style is 1.86 mag shallower than PCA. |
