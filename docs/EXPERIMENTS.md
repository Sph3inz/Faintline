# Experiment log

What was run, in order. Results and corrections are numbered in [FINDINGS.md](FINDINGS.md).

## Protocol

1. Write the question and the prediction before running, for frozen tests as a `PREREG_*.md` file.
2. Keep the test field out of every choice. Log every deviation in the same file.
3. Compare methods on the same objects, at equal false alarms.
4. Record failures too.

## 2026-12-20: completeness redo (invalid)

- Protocol: `docs/PREREG_REDO_2026-12-20.md` (fixed before running).
- Driver: `completeness_redo/driver.py` (retired).
- Result: **invalid** (injections 4.9 mag too bright). The code and log are not in the repository.

## 2026-12-20: diagnosis (exploratory)

- Script `completeness_redo/diagnose.py` (retired), output `runs/diagnose_2026-12-20.json`.
- 600 correctly scaled injections in the raw `s019-c1-4` cube, forced photometry at the true track.
- Result: FINDINGS.md rows 17-23.

## 2026-12-20: search v3

- Package: `src/faintline/search`. Scripts: `scripts/studies/preprocessing.py`, `blind_search.py`, `compare_arms.py`, `identify_detections.py`.
- Tuned on four development CCDs, protocol frozen before the held-out run. Run 1 failed on a sign bug; run 2 repeated it fixed.
- Outputs: `runs/search_v3/` (`before_sign_fix/` and `run_fix_*`). Tuning used the flipped tracks, which
  changes direction but not noise; the fixed runs give similar depths.
- Result: FINDINGS.md rows 24-33.

## 2026-12-20: telescope world model

- `scripts/train_world_model.py` (leave one CCD out, held-out gain logged every 250 steps), `compare_arms.py`, `studies/simple_filters.py`,
  `studies/catalogue_accuracy.py`. Outputs in `runs/world/`; superseded runs are not in the repository.
- Both trainings were stopped at step 1000 of 4000 on request; checkpoints hold optimiser state and can resume.
- Result: FINDINGS.md rows 34-40.

## 2026-12-20: Faintline demo

- `gather_demo.py`: 4 blind searches of 700 injected objects on each of `s013-c1-4` and `s018-c1-4` (both unseen). At z>=6.5 the model
  found 1,453 and 2,107 of 2,800 each; 512 of all 3,573 shown detections were missed by PCA. New random objects, same two CCDs.
- Real objects recovered: 13, of which 3 on unseen `s018-c1-4` (1994 TB z 6.7 against 6.3 for PCA) and 10 on sector 19, which this model
  trained on. Page in `web/`.

## 2026-12-20: published depth

- Han et al. 2026 (arXiv 2611.18452) report V50 = 21.57 in V for known TNOs, blind, one sector, before quality cuts, local S/N >= 7.95
  (checked in the paper). With V-T of about 0.6, ours is about V 21.7 on `s018` and 20.9 to 21.0 on `s013`. Not a same-CCD test, so no
  claim to beat it.

## 2026-12-20: code reorganised as `faintline`

- Package renamed and split into modules; scripts share one data loader and one set of metrics.
- Checked by repeating the Sector 18 blind search with both methods: all 600 scores, both tables and all detections are identical to the stored
  runs. The explorer's real objects and the 17-filter study also repeat exactly. 250 training steps: +0.155 mag against +0.157 before.
