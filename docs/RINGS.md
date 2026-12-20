# Ring card: Faintline (tess-hunt)

Mode: research
Owner: Mohamed
Updated: 2026-12-20
Portfolio row: yes

## Rings
- R1 Arena: Space-telescope time-series ML for faint moving Solar System objects (TNOs / asteroids) in crowded Milky Way fields
- R2 Vertical: Crowded Milky Way Galactic Plane sectors in NASA TESS FFIs (where classical starlight subtraction leaks residuals and triggers false positives)
- R3 Lever: Classical median/PCA starlight subtraction + curved-orbit GPU shift-and-stack (baseline wall to measure first on Sector 19 Cam 1 CCD 4 containing TESS TNO-2 / 2010 WD81)
- R4 Wedge: Beat classical shift-and-stack (and MIT Te Han et al. 50% recall at V=21.6) on real JPL/MPC known objects + synthetic faint injections at matched false-positive rate in crowded Milky Way fields
- R5 Setup: 5 full float32 2-hour-coadded TESS Milky Way CCD-sectors (~26 GB total, <40 GB budget) from open AWS S3 (`s3://stpubdata/tess/public/ffi/`) + MPCORB/Distant/CometEls + JPL Horizons observer `-95` (`C57`) ground-truth tracks; Kaggle CPU jobs + RTX PRO 6000 GPU
- R6 Invention: Counterfactual Hierarchical Physics-JEPA + Whitened Shift-and-Stack (Stage 1: Temporal H-Net telemetry/Gaia-conditioned linear background + heteroscedastic variance map; Stage 2: exact linear whitened curved-orbit GPU shift-and-stack; Stage 3: H-JEPA + SIGReg + Counterfactual residual-reuse trajectory-tube vetter)

## Load-bearing ring
R3 -> R4. If classical starlight subtraction + whitened shift-and-stack is already photon-noise-limited in our Milky Way CCDs, Stage 1 and Stage 3 have no residual floor to beat.

## Evidence
- R1, R2: locked (literature verified: Te Han et al. arXiv:2611.18452, W-Net arXiv:2605.12391, H-Net arXiv:2507.07955, H-JEPA arXiv:2610.06805, Counterfactual World Models arXiv:2611.24778)
- R5: locked (5/5 float32 2-hr TESS Milky Way CCD-sectors, ~24.4 GB `< 40 GB` budget: `s019-c1-4` held-out test, `s019-c1-3`, `s018-c1-4`, `s007-c1-4`, `s013-c1-4`; plus `MPCORB.DAT.gz`, `Distant.txt`, `CometEls.txt` and JPL Horizons `@-95` tracks in `runs/s019_horizons.json`)
- R3: locked (`src/real_s019_recovery.py`, `runs/jpl_recoveries.json`: classical subtraction + curved shift-and-stack recovered 8/8 real known objects on `s019-c1-4`, incl. `2010 WD81 / TESS TNO-2` at 11.6 sigma, `143991 2003 YO179` at 6.3 sigma, `2018 RW137` at 6.2 sigma; full-CCD blind sweep `bg_mad = 2.46`, mean blind `z = 2.23` at 6 interior TNOs)
- R4/R6: locked with caveats (`src/train_ch_tess_v4.py`, `runs/ch_tess_v4_16k_12k_metrics.jsonl`, `runs/curved_blind_v2.json`):
  - Stage 1 Temporal H-Net refiner (16k steps, best @ 9.5k): mean real TNO SNR on held-out `s019-c1-4` `6.82 -> 8.61 sigma` (+26.2%), `V50` `20.30 -> 21.30` (peak `21.50`), `null_mad` `2.735 -> 1.522` (-44.4%). Caveat: `chunk_rate = 0.884` (`ratio = 2.05`), so gain came from blind-spot temporal transformer + learned heteroscedastic variance weighting, not 4x dynamic chunking.
  - Head-to-head full-CCD blind sweep (10.9B curved tracks, `s019-c1-4`): Stage 1 H-Net cut `bg_mad` `2.46 -> 1.05`, raised mean blind `z` at 6 interior TNOs `2.23 -> 6.59` (3.0x, 7/7 TNOs improved), recovering `84922 (2003 VS2)` #1 (`z=24.55`) and `19521 Chaos` #8 (`z=7.49`) blind.
  - Stage 3 H-JEPA + SIGReg + Counterfactuals vs matched 3D-CNN (12k steps, synthetic faint TNO positives vs hard Milky Way star-dipole FPs): peak all-mag AUC `0.9936` vs `0.9878`; peak faint (`V >= 21.0`) AUC `0.9873` vs `0.9752` (49% fewer faint errors). Caveat: Stage 3 positives are synthetic injections, not real TNOs.
  - Glare-gated 5-CCD hunt v2 (`src/deep_robust_hunt.py`, `runs/deep_robust_hunt_v2.json`, 59.0B curved tracks, 385.8 s): wired per-frame glare MAD rejection (`< 3x median`), local spatial-sky-subtracted compact PSF check (`raw_bg_sub_center >= 1.5 sigma`), and ecliptic velocity tagging. Dropped 9-79 glare frames per CCD; `bg_mad` plunged to **`0.66 - 0.89`** (vs `~1.05` v1, `2.46` classical). Eliminated all 6 prior uncataloged artifacts (incl. `s018-c1-4` `#3`). Returned **`22`** survivors: **`18/22` (81.8%)** known real objects, **`4`** uncataloged (`3` prograde incl. 2 JPL-matched nearby retrograde MBAs, **`1` retrograde** candidate: `tess-s019-c1-4` `RA=89.73833, Dec=+36.24058`, `2019-12-11 16:38 UTC`, `dLon=-45.5"/day`, H-Net PSF peak `+5.3 sigma`, `qs=[1.85, 2.84, 0.36, 4.67]`, `raw_psf=+3.95 sigma`, `rawQ=[3.82, 2.11, -0.15, 0.30]`, **0** JPL SSD `sb_ident.api` matches in `12'` to `V <= 26.0`). Caveat: passes near a `G=15.01` star (`med=81`) at `t_mid` and has a 6-bin masked gap (bins 19-24). Unverified candidate, not a confirmed discovery.

## Update 2026-12-20 (supersedes the R3, R4 and R6 evidence above)
- R3: relocked on search v3 (PCA-10 + inverse-variance weighting + per-frame orbit stacking): 7 known distant objects found blind.
- R6 Stage 1 (H-Net): refuted, adds nothing over PCA-10. Stage 3 (vetter): untested on real search output.
- All legacy "known/uncatalogued" labels are void (Earth position sign bug). The retrograde candidate is not supported.
- R6 telescope world model: beats R3 by 0.275 mag (95% CI 0.22 to 0.34) at matched false alarms on two CCDs left out of training, one seed. Not locked
  until it repeats on a CCD never used here.
- Details: `docs/FINDINGS.md` rows 24-40.

## Next transition
R4: a genuinely fresh held-out test, on a CCD never used here, with the search settings and the world model frozen.

## Next action
Download one new Milky Way CCD-sector, run search v3 once, and compare with every known distant object on it.

## Kill criteria
If Stage 1 (Temporal H-Net background/variance) + Stage 3 (H-JEPA counterfactual vetter) fail to improve 50% completeness by at least +0.25 mag or cut false positives by >= 2x over classical subtraction + ResNet vetter on held-out Milky Way CCDs, stop architecture work and report the negative result.

## Knowledge carried
Open S3 TESS 2-hour coadd pipeline, exact TESS `-95` JPL/MPC pixel-track ground-truth generator, GPU curved shift-and-stack benchmark harness.
