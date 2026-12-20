---
library_name: pytorch
pipeline_tag: other
tags:
  - astronomy
  - tess
  - trans-neptunian-objects
  - denoising
  - world-model
  - safetensors
---

# Faintline world model

A small model that predicts the noise in NASA TESS images, so that distant Solar System objects too faint to see in any single image can be found by adding many images together.

**Code, method and 3D explorer: [github.com/Sph3inz/Faintline](https://github.com/Sph3inz/Faintline)**

![Share of simulated objects found against brightness, for this model and PCA](images/recall.png)

## Files

Each file was trained with one patch of sky left out. **Test each one only on the field in its name.** The loader refuses a field the model trained on if you pass `unseen`.

| File | Field left out | Trained on |
|---|---|---|
| `world_tess-s013-c1-4.safetensors` | Sector 13, camera 1, CCD 4 (very crowded) | Sectors 7, 18 and 19 (two CCDs) |
| `world_tess-s018-c1-4.safetensors` | Sector 18, camera 1, CCD 4 | Sectors 7, 13 and 19 (two CCDs) |

For a field that is in neither list, either file can be used. `config.json` holds the search settings the models were trained with.

## Use

```bash
git clone https://github.com/Sph3inz/Faintline.git && cd Faintline
pip install -e ".[gpu]" huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from faintline.models.world import load_world

path = hf_hub_download("Sph3inxz/faintline", "world_tess-s018-c1-4.safetensors")
model, facts = load_world(path, device="cuda", unseen="tess-s018-c1-4")
```

To run a full search, pass the file to `scripts/blind_search.py --arm world --checkpoint <path>`. The input is a cube of 2-hour TESS averages, which `scripts/build_cubes.py` makes from the public archive.

## The model

380,658 parameters. A small convolutional network reads the star field, and a transformer reads the state of the telescope over time. Together they predict the leftover noise in each pixel and how far to trust that pixel. Before training it gives exactly the result of PCA, so everything it adds is a gain over that baseline.

The training loss is the detection strength of simulated objects after the whole search: cleaning, weighting, shifting and adding along real orbits. Objects are added to the raw images. Each model was trained for 1,000 steps with one seed.

## Results

Blind search on the field left out, 600 simulated objects each. The number is the TESS magnitude where half the objects are found at 6.5σ; larger is fainter, so better.

| Field | PCA | This model | Gain (95% interval) | False alarms, PCA / model |
|---|---|---|---|---|
| Sector 13 | 19.91 | **20.32** | +0.41 (0.31 to 0.52) | 0 / 0 |
| Sector 18 | 20.91 | **21.09** | +0.19 (0.14 to 0.26) | 1 / 0 |

With both methods set to the same number of false alarms, the gain over both fields is +0.28 magnitudes (0.22 to 0.34).

## Limits

- Scores on these two fields guided fixes to the training, so a test on a field never used in this work is still needed.
- One seed per field. The spread between training runs is not known.
- Mostly tested on simulated objects. Two real objects in Sector 18 also gained: 1995 SM55 from 19.2σ to 23.1σ, and 2002 VR128 from 10.9σ to 12.7σ.
- Made for slow, distant objects at 28 to 80 AU in 2-hour TESS averages of the Milky Way. Other telescopes and faster objects are untested.
- It is not ahead of the best published search. [Han et al. 2026](https://arxiv.org/abs/2611.18452) report V = 21.6 for half of known objects found, on different images.
