# Reproduce the results

## Set up

```bash
pip install -e ".[gpu,dev]"
pytest
```

Two environment variables say where things live. Both have defaults inside the repository.

| Variable | Default | Holds |
|---|---|---|
| `TESS_DATA_ROOT` | `data/` | One folder per CCD, and the orbit catalogues |
| `TESS_WORK_ROOT` | `work/` | Everything the scripts write |

Results were made on one RTX PRO 6000 (96 GB). The search and training hold full cubes in GPU memory and have not been tried on smaller cards.

## Data

```bash
python scripts/build_cubes.py 18 1 4 --catalogues
```

This streams one sector of one CCD from the public archive (about 40 GB), averages every four frames and keeps about 5 GB:

```
data/tess-s018-c1-4/
  cube.npy      (T, 2048, 2048) float32, electrons per second, 2-hour averages
  meta.json     mid-time of every average
  wcs_mid.hdr   sky coordinates of a frame near mid-sector
```

The five CCDs used here are sector 7, 13, 18 and 19 on camera 1, CCD 4, and sector 19 on camera 1, CCD 3.

The module behind this script is a tidied version of the one that made our cubes. It is tested offline, but has not been run against the live archive since.

## Blind search

```bash
python scripts/blind_search.py tess-s018-c1-4 --arm pca --tag wbase
python scripts/blind_search.py tess-s018-c1-4 --arm world --tag wk1 --checkpoint runs/world/world_k1_tess-s018-c1-4.pt
python scripts/compare_arms.py wk1 wbase tess-s018-c1-4
python scripts/identify_detections.py wk1 tess-s018-c1-4
```

Each checkpoint must be used on the field in its name. A model that trained on the field is refused. The frozen test field also needs `--final`.

**Without a GPU or data** you can recompute the headline table from the stored runs (several minutes on a laptop):

```bash
python scripts/compare_arms.py wk1 wbase tess-s013-c1-4 tess-s018-c1-4 --folder runs/world
python scripts/make_figures.py
```

## Training

```bash
python scripts/train_world_model.py tess-s018-c1-4 --tag mine --steps 1000 --horizon 4000
```

This trains on the other four CCDs. Every 250 steps it prints the gain on strips kept out of training, and the gain on the left-out field through the full chain. The released models are at step 1,000 of a 4,000-step schedule that was stopped early, hence `--horizon`. Use `--resume <checkpoint>` to continue.

## Released weights

`scripts/export_weights.py` writes the [Hugging Face release](https://huggingface.co/Sph3inxz/faintline) from the checkpoints in `runs/world`: the same weights without training state, plus `config.json` and the [model card](MODEL_CARD.md). Every script takes either file.

## Other experiments

| Script | Question |
|---|---|
| `scripts/studies/preprocessing.py` | Which background and PCA settings go deepest? |
| `scripts/studies/simple_filters.py` | Can a better simple filter match the model? |
| `scripts/studies/noise_structure.py` | How far is the noise from the photon limit, and does the star field predict it? |
| `scripts/studies/catalogue_accuracy.py` | How accurate are predicted positions of known asteroids? |
| `scripts/verify_checkpoint.py` | Is the Stage 1 checkpoint the original file? |

## Data for the explorer

The explorer shows the three never-seen fields of the benchmark. `evaluate_counterfactual.py --demo` writes the cutouts and `pack_v2.py` turns them into what the page loads.

```bash
python scripts/evaluate_counterfactual.py tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 --objects 1000 --demo 60 \
    --only pca released-world --released tess-s013-c1-4=runs/world/world_k1_tess-s013-c1-4.pt
cp -r $TESS_WORK_ROOT/demo runs/v2/
python scripts/pack_v2.py runs/v2              # full set in web/public/data, ignored by git
python scripts/pack_v2.py runs/v2 --sample 47  # the small set in the repository
```

## How closely do reruns agree?

After the code was reorganised, the blind search of Sector 18 was repeated with both methods: every score of all 600 objects was identical to the stored run. A repeat of the first 250 training steps gave +0.155 mag on the left-out field against +0.157 before; training on a GPU is not exactly repeatable.

## Second-generation models

Cubes come from `scripts/build_cubes.py`, one per CCD. Set `TESS_DATA_ROOT` and `TESS_WORK_ROOT`.

```bash
T="tess-s008-c1-4 tess-s017-c1-4 tess-s021-c1-4"
python scripts/train_counterfactual.py --minutes 16 --seeds 0 --train $T
python scripts/finetune_search.py --init $TESS_WORK_ROOT/counterfactual_seed0.pt \
    --base runs/world/world_k1_tess-s013-c1-4.pt --validation tess-s013-c1-4 --name refiner --lr 3e-4
python scripts/evaluate_counterfactual.py tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 \
    --checkpoints $TESS_WORK_ROOT/counterfactual_seed0.pt $TESS_WORK_ROOT/refiner.pt \
    --released tess-s013-c1-4=runs/world/world_k1_tess-s013-c1-4.pt --objects 1000 --demo 60 \
    --headline world-refined --no-ablate
python scripts/report_counterfactual.py $TESS_WORK_ROOT tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 \
    --out $TESS_WORK_ROOT/report_sealed.json
python scripts/evaluate_counterfactual.py tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 --only kbmod-style \
    --objects 1000                                  # the KBMOD-style benchmark on its own
python scripts/pack_v2.py $TESS_WORK_ROOT           # explorer data
```

The stored results are in `runs/v2`. From them, on a laptop and without any TESS data:

```bash
python scripts/report_counterfactual.py runs/v2 tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 --out runs/v2/report_sealed.json
pip install -e ".[report]"
python scripts/make_report_figures.py runs/v2 --out docs/figures
python scripts/make_presentation.py
```
