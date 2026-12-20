# Pre-registration: completeness and baseline redo (2026-12-20)

Written before any run. Changes after launch must be logged as deviations at the bottom.

## Question

Does the Stage 1 H-Net (with the v2 gates) recover more injected faint movers than the whitening-only
classical arm, at the same false-positive level, on a CCD the model never saw?

## Fixed choices

| Item | Value | Why |
|---|---|---|
| Held-out CCD | `tess-s019-c1-4` (test only) | Same CCD as before, so results compare to the old ones. Never used to pick a checkpoint in this redo. |
| Checkpoint | `runs/ckpt_s1_best.pt`, step 9500, SHA-256 `368c7353bf16…` | Fixed as stated in the old report. This redo does not re-select a step. |
| Arms | (A) `classical`: H-Net with zero-initialised output head = whitening-only; (B) `hnet`: trained Stage 1 | A is the identity baseline the model starts from. |
| Search | legacy `deep_robust_hunt.scan_ccd_robust`, unchanged (curved shift-and-stack, K=36 bins, gates A/B/C) | Same search for both arms; only the background model differs. |
| Injections | 40 per seed, V = 19.0, 19.5, ..., 22.5 (8 bins × 5 objects) | Covers the faint regime where the claimed gain matters. |
| Injection amplitude | `mag_to_flux(V) × 3.2` in whitened units, added to the raw cube as `× σ_pix` | Same convention as `train_ch_tess_v4.py` line 647. |
| Injection geometry | Linear pixel tracks, vx ∈ grid, vy ∈ grid, start positions random with ≥60 px separation, on kept frames only | The search grid is linear in pixels, so injecting the same model isolates search completeness (not orbit-model error). |
| Seeds | 3 (seeds 1, 2, 3) | Minimum for a spread estimate. |
| Recovery | a survivor within 3 px of the injection position at mid-time, and |vx − vx_true| ≤ 0.012 | Tolerance: half a grid step plus pixel rounding. |
| False positives | survivors that match no injection | Proxy only: uncatalogued matches need JPL lookups, which are out of this run. |

## Metrics

1. Recall vs V (per bin, per arm), pooled over seeds, with bootstrap 95% CI over injections.
2. Survivors per CCD per arm, and survivors not matching an injection (FP proxy).
3. `bg_mad` per arm (noise-floor check, same as the earlier reports).
4. Median and mean recall for V ≤ 21.5 (the faint regime) per arm.

## Decision rule (fixed now)

- **H-Net beats classical** if the recall difference at V ≤ 21.5 is positive and its 95% bootstrap CI
  excludes 0, and FP-proxy count does not rise by more than 20%.
- **Otherwise** the claim "H-Net gain in search completeness" is not supported at this checkpoint.

## Not in this run (explicit)

- Gates-off arm (the legacy scan has no flag to disable gates; adding one changes the code).
- Temporal-median and PCA-k baselines.
- Te Han et al. comparison (their injection set differs; needs a matched re-injection).
- Stage 3 vetter (no saved weights).
- Other CCDs for the train/held-out split.

## Deviations

**RUN INVALID. Do not cite its recall numbers.** Ran 2026-12-20 on the live RTX PRO 6000 session, 3 seeds.
Output of the rule: faint recall difference +0.022, 95% CI [-0.033, +0.078], "not supported".

1. Injection amplitude was wrong. The legacy code adds `flux x PSF` (PSF sums to 1) in raw units. The driver
   added `flux x 3.2 x 7.29` with the PSF *peak* set to 1, about 94 times (4.9 mag) too bright. The protocol
   table above describes the same wrong scaling. The injected cores were then removed by the 4.5 sigma clip.
2. The scan examines at most 50 peaks per CCD, so its recall is also limited by that cap.
3. Replaced by the exploratory `kaggle/completeness_redo/diagnose.py` (see FINDINGS.md, rows 17-23).
