# Development

## Code layout

```
src/faintline/
  physics.py, gates.py      magnitudes, orbits, Earth's position; bad-frame detection
  data.py, ffi.py           load cubes; build them from the public archive
  catalogue.py              known objects placed on a CCD
  metrics.py                strength at known paths, V50, paired gain
  search/                   preprocess -> tracks -> stacking, plus simulated objects
  models/world/             features, network, objective, inference
  training/                 batches, scoring, held-out monitor
  stage1/                   the earlier H-Net, kept as a benchmark row
scripts/                    command-line tools, one per task
web/src/
  lib/                      data loading and search rules, no React
  scene/                    Three.js: space, landscapes, shaders
  components/               panels, one per file
```

Imports go one way: `physics` and `search` know nothing about models, models know nothing about training, and scripts know about everything. The search takes any noise model that returns a matched-filter numerator and an inverse variance per frame.

## Rules

1. **Paths** come from `faintline.config.load_paths()`. Nothing else names a location.
2. **Checkpoints** are loaded with `weights_only=True`, so a file cannot run code.
3. **Never test on training data.** `load_world(..., unseen=slug)` refuses a model that saw the field. Do not work around it.
4. **Simulated objects go into raw images**, before any processing. Adding them later hides the light the processing removes.
5. **Compare methods on the same objects**, at equal false alarms. `compare_arms.py` stops if the objects differ.
6. **Write failures down** in [FINDINGS.md](FINDINGS.md), next to the successes.

## Checks

```bash
ruff check . && ruff format --check .
pytest
cd web && npm run check && npm test && npm run build
```

GitHub runs the same on every push ([`.github/workflows/checks.yml`](../.github/workflows/checks.yml)).

The tests that matter most:

| Test | Guards against |
|---|---|
| `test_full_ccd_pass_of_untrained_model_equals_the_search_baseline` | A model that is ahead of, or behind, PCA before training |
| `test_noise_estimate_cannot_see_the_object` | The model learning to hide what we look for |
| `test_cover_keeps_every_track_close` | Gaps between orbit templates |
| `test_pure_noise_has_unit_scatter` | A σ that is not a σ |
| Earth position against known values | The sign error that spoiled the first frozen run |

## Add a noise model

1. Write a function from a raw cube to `(numerator, inverse variance)`, both shaped as `matched_frames` returns them.
2. Add it as an arm in `preparer` in `scripts/blind_search.py`.
3. Run it and PCA with the same `--seed` and `--objects`, then `compare_arms.py`.

## Names

CCDs are `tess-s<sector>-c<camera>-<ccd>`, for example `tess-s018-c1-4`. Results are `run_<tag>_<ccd>.json`. In `runs/world`, `wbase` is PCA and `wk1` is the world model at step 1,000.
