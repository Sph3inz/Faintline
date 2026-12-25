# Faintline

**Finds distant Solar System objects that are too faint to see in any single NASA TESS image.**

Faintline adds up about 200 images along every path a distant object could have taken. A small learned model first predicts the telescope's noise, pixel by pixel, so the faint signal stands out sooner.

## Project deliverables

| Deliverable | Where |
|---|---|
| **Presentation** (problem, review of 5 papers, method, contribution, results) | [**presentation/Faintline.pptx**](presentation/Faintline.pptx) |
| Source code | [src/faintline](src/faintline), [scripts](scripts), [tests](tests), [web](web) |
| Training pipeline | [scripts/train_world_model.py](scripts/train_world_model.py), commands in [Train and evaluate](#train-and-evaluate) |
| Evaluation pipeline | [scripts/evaluate_counterfactual.py](scripts/evaluate_counterfactual.py) and [scripts/report_counterfactual.py](scripts/report_counterfactual.py) |
| Results and protocol | [docs/BENCHMARKS.md](docs/BENCHMARKS.md), stored runs in [runs/v2](runs/v2) |

**Weights:** [huggingface.co/Sph3inxz/faintline](https://huggingface.co/Sph3inxz/faintline) · **Method:** [docs/METHOD.md](docs/METHOD.md) · **Benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

![The Solar System with every detection placed in it, inside the beams TESS looked along](docs/images/space.jpg)

## Results

On **three patches of sky the model never saw**, the learned world model reaches **0.26 magnitudes deeper** than the same search with PCA (principal component analysis, the standard way to remove shared noise). That means objects sending about 21% less light, found in the same images.

![Share of simulated objects found against brightness, for six methods](docs/figures/recall_all.png)

| Method (3,000 simulated objects, Sectors 6, 12, 20) | Half found at | vs PCA | Signal strength | Real objects found blind |
|---|---|---|---|---|
| **Faintline world model** | **21.16** | **+0.26** (0.23 to 0.29) | **×1.26** | **10** |
| Blind-spot denoiser (self-supervised network) | 20.93 | +0.03 | ×1.07 | 8 |
| PCA search | 20.91 | 0 | ×1.00 | 8 |
| Causal pixel model | 20.91 | 0.00 | ×0.98 | 7 |
| Running-template difference | 20.70 | −0.21 | ×0.81 | 7 |
| KBMOD-style (static template, sigma-G) | 19.05 | −1.86 | ×0.24 | 0 |

Magnitudes are in the TESS band, and larger means fainter. Every method gets the same objects, the same orbit templates and the same false-alarm budget. The world model finds every real object PCA finds, and two more: 2010 GF65 and 2013 JW63.

| The same object, more clearly | Ahead at every false-alarm budget |
|---|---|
| ![A real object rising out of the noise as frames are added, PCA above and the world model below](docs/figures/emergence.png) | ![Objects found against false alarms allowed](docs/figures/operating_curve.png) |

Protocol, all numbers and the earlier two-field test: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Slides: [presentation/Faintline.pptx](presentation/Faintline.pptx).

## Try the 3D explorer

You need [Node.js](https://nodejs.org) 20.19 or newer. No GPU server or data download: a sample of 181 detections is included.

```bash
git clone https://github.com/Sph3inz/Faintline.git
cd Faintline/web
npm install
npm run dev
```

Open http://127.0.0.1:5183, type a question such as `faint objects that PCA missed`, and pick a result.

| Search in plain words | See the evidence |
|---|---|
| ![Search results with the matching objects lit up in space](docs/images/search.jpg) | ![Two 3D signal landscapes: the same object through PCA and through the world model](docs/images/evidence.jpg) |

The landscapes are the measured signal around one object. Press play to watch it rise out of the noise as more days are added. The TESS images, signals and paths are measured, most objects are simulated and marked as such, and the background stars and Kuiper belt dust are only drawn. More in [web/README.md](web/README.md).

## How it works

```mermaid
flowchart LR
    A[TESS images<br/>2-hour averages] --> B[Remove stars<br/>and background]
    B --> C{Noise model}
    C -->|baseline| D[PCA per tile]
    C -->|learned| E[Telescope world model]
    D --> F[Weight every pixel<br/>by its noise]
    E --> F
    F --> G[Shift and add along<br/>every possible orbit]
    G --> H[Keep steady signals<br/>above 6.5σ]
    H --> I[Match with<br/>known objects]
```

1. **Clean.** Stars do not move, so each pixel's own average over nearby hours is subtracted.
2. **Predict the noise.** The world model reads the star field and the state of the telescope, and predicts what is left in each pixel and how much to trust it.
3. **Shift and add.** Images are added along real orbits, 28 to 80 times the Earth's distance from the Sun.
4. **Check.** A find must be steady over the whole month. False alarms are counted by searching the same images along mirrored paths, which no distant object follows.

The full method, with the reasoning behind each choice: [docs/METHOD.md](docs/METHOD.md).

## Run the search yourself

You need Python 3.10 or newer and an NVIDIA GPU. The full search was run on a 96 GB card and has not been tried on smaller ones.

```bash
pip install -e ".[gpu,dev]"
pytest                                             # needs no data; CPU or GPU

python scripts/build_cubes.py 18 1 4 --catalogues  # sector, camera, CCD: streams about 40 GB, keeps about 5 GB
python scripts/blind_search.py tess-s018-c1-4 --arm world --checkpoint runs/world/world_k1_tess-s018-c1-4.pt
python scripts/identify_detections.py world tess-s018-c1-4
```

The same weights, without training state, are on [Hugging Face](https://huggingface.co/Sph3inxz/faintline) and work in place of the `.pt` file. Training, comparisons and the data format: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Train and evaluate

```bash
pip install -e ".[gpu,dev,report]"
export TESS_DATA_ROOT=data TESS_WORK_ROOT=work        # PowerShell: $env:TESS_DATA_ROOT="data"

# 1. data: one cube per CCD (sector camera ccd)
python scripts/build_cubes.py 18 1 4 --catalogues      # repeat for 7 1 4, 13 1 4, 19 1 3, 19 1 4 and the test fields

# 2. train the world model, leaving one field out
python scripts/train_world_model.py tess-s013-c1-4 --tag mine --steps 1000 --horizon 4000

# 3. evaluate on fields it never saw, against the other methods
python scripts/evaluate_counterfactual.py tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 --objects 1000 \
    --released tess-s013-c1-4=runs/world/world_k1_tess-s013-c1-4.pt

# 4. tables and figures from the stored results (no GPU or TESS data needed)
python scripts/report_counterfactual.py runs/v2 tess-s006-c1-4 tess-s012-c1-4 tess-s020-c1-4 --out runs/v2/report_sealed.json
python scripts/make_report_figures.py runs/v2 --out docs/figures
```

Full commands, including the other trained methods: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## What is where

```
src/faintline/     the library: search, world model, comparison methods, training, data, metrics
scripts/           command-line tools; scripts/studies holds one-off experiments
web/               the 3D explorer (React, Three.js)
runs/              trained models and the stored results behind the numbers above
presentation/      project slides, built by scripts/make_presentation.py
tests/             Python tests; the web tests sit in web/src/lib
docs/              method, benchmarks, how to reproduce, research log
```

| Read | For |
|---|---|
| [docs/METHOD.md](docs/METHOD.md) | How the search and the model work, and why |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Every result and its protocol |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Commands from raw data to each result |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Code layout, rules, tests, how to add a method |
| [docs/FINDINGS.md](docs/FINDINGS.md) | The research log |

## Credits

Images from NASA's [TESS mission](https://tess.mit.edu), through the public archive at MAST. Orbits from the [Minor Planet Center](https://www.minorplanetcenter.net) and JPL Horizons.
