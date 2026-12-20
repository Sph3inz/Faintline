# Faintline

**Finds distant Solar System objects that are too faint to see in any single NASA TESS image.**

Faintline adds up about 200 images along every path a distant object could have taken. A small learned model first predicts the telescope's noise, pixel by pixel, so the faint signal stands out sooner.

**Weights:** [huggingface.co/Sph3inxz/faintline](https://huggingface.co/Sph3inxz/faintline) · **Method:** [docs/METHOD.md](docs/METHOD.md) · **Benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

![The Solar System with every detection placed in it, inside the beams TESS looked along](docs/images/space.jpg)

## Results

On two patches of sky the model never trained on, it finds objects about **0.3 magnitudes fainter** than the same search with PCA (principal component analysis, a standard way to remove shared noise), with no more false alarms.

![Share of simulated objects found against brightness, for the world model and PCA](docs/images/recall.png)

| Blind search, 600 simulated objects per field | PCA | World model | Gain (95% interval) |
|---|---|---|---|
| Sector 13, very crowded: half found at | 19.91 | **20.32** | +0.41 (0.31 to 0.52) |
| Sector 18: half found at | 20.91 | **21.09** | +0.19 (0.14 to 0.26) |
| Both fields, equal number of false alarms | 20.57 | **20.84** | +0.28 (0.22 to 0.34) |
| False alarms at 6.5σ, both fields | 1 | **0** | |
| Real object 1995 SM55 | 19.2σ | **23.1σ** | |
| Real object 2002 VR128 | 10.9σ | **12.7σ** | |

Magnitudes are in the TESS band, and larger means fainter.

**What this does not show yet**
- The scores on these two fields guided fixes to the training, so a field nobody has touched is still needed. There is one training run per field.
- It is not ahead of the best published search. [Han et al. 2026](https://arxiv.org/abs/2611.18452) report half found at V = 21.6. Converted to V, Faintline is roughly level in Sector 18 and about 0.6 magnitudes behind in the crowded field, and the two were never run on the same images.

All numbers, how they were measured and what failed: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Try the 3D explorer

You need [Node.js](https://nodejs.org) 20.19 or newer. No GPU server or data download: a sample of 173 detections is included.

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

## What is where

```
src/faintline/     the library: search, world model, training, data, metrics
scripts/           command-line tools; scripts/studies holds one-off experiments
web/               the 3D explorer (React, Three.js)
runs/              trained models and the stored results behind the numbers above
tests/             Python tests; the web tests sit in web/src/lib
docs/              method, benchmarks, how to reproduce, research log
```

| Read | For |
|---|---|
| [docs/METHOD.md](docs/METHOD.md) | How the search and the model work, and why |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Every result, its protocol and its limits |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Commands from raw data to each result |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Code layout, rules, tests, how to add a method |
| [docs/FINDINGS.md](docs/FINDINGS.md) | The research log, including mistakes and negative results |

## Credits

Images from NASA's [TESS mission](https://tess.mit.edu), through the public archive at MAST. Orbits from the [Minor Planet Center](https://www.minorplanetcenter.net) and JPL Horizons.
