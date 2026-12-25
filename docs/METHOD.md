# Method

## The problem

A distant object such as 2002 VR128 gives TESS less light per image than the random noise of one pixel. It also moves, about 4 pixels a day, so averaging the images blurs it away. The way out is to shift every image along the object's path and then add. Signal grows with the number of images, noise only with its square root.

Two things limit how faint this can go:
- The path is unknown, so many must be tried, and each try is a chance for noise to look like a signal.
- In the Milky Way the noise is not random. The telescope drifts by small fractions of a pixel, and thousands of stars leak light that rises and falls together.

Faintline's search handles the first. The world model is about the second.

## The search

Code: [`src/faintline/search`](../src/faintline/search). Input is a cube of 2-hour averages, `(T, 2048, 2048)`, with T about 200 to 300.

| Step | What it does | Why |
|---|---|---|
| `glare_frame_mask` | Drops frames flooded by stray light from Earth or Moon | A few bad frames can dominate a sum |
| `subtract_sky` | Removes each frame's smooth background | Scattered light changes by the hour |
| `whiten` | Subtracts each pixel's own mean over 12 frames either side, leaving out 2 around the frame itself, then divides by the pixel's noise | Stars are constant and cancel; a moving object mostly survives |
| `remove_modes` | In every 64-pixel tile, removes the 10 strongest patterns shared in time (PCA) | Drift moves all stars together. This alone gains 0.17 mag |
| `frame_weights` | Weights each 16-pixel tile in each frame by how quiet it is | Quiet data should count for more |
| `matched_frames` | Smooths with the telescope's blur | Best sum for a point of light |
| `orbit_tracks`, `cover` | Draws 1,500 bound orbits at 28 to 80 AU and keeps the fewest templates that stay within 0.6 pixels of all of them | 174 paths cover Sector 18; no path is wasted on impossible motion |
| `search` | Shifts and adds every frame separately for every template | Adding frames into bins first blurs the object and costs up to 0.36 mag |
| `candidates` | Keeps peaks above threshold whose brightness is steady over four quarters of the month | Flares and star residue come and go |

Strength `z` is the sum in units of the noise measured in the same map, so 6.5σ means the same in quiet and crowded sky.

**False alarms are measured, not assumed.** The same cube is searched along mirrored paths. Near opposition distant objects appear to move backwards, so nothing real follows the mirrored ones, yet they cross the same stars and the same noise. Whatever they find is a false alarm.

## The world model

Code: [`src/faintline/models/world`](../src/faintline/models/world), 380,658 parameters.

PCA finds shared patterns but knows nothing about where the stars are or what the telescope is doing. The world model predicts the noise from both. One CCD is left out of every training run and used only for testing.

```mermaid
flowchart TB
    S[Star field<br/>image, its slopes, noise level] --> SE[Small conv net]
    T[Telescope state<br/>20 numbers per tile and frame] --> TR[Transformer over time]
    SE --> R[Response patterns<br/>what drift does to these stars]
    SE --> L[Local predictors<br/>from pixels around, never the centre]
    SE --> V[Noise level per pixel and frame]
    TR --> V
    R --> O[Cleaned pixel]
    L --> O
    V --> W[Weight]
```

**It starts as PCA.** All output layers begin at zero, so the untrained model gives exactly the PCA result. A test checks this. Anything training adds is a gain over the baseline.

**It cannot hide an object by accident.** Every subtraction is linear in the data once the star field and state are fixed, so the light an object loses can be measured. The noise level of a pixel is estimated without looking at pixels an object there would light up. Otherwise the model learns to distrust anything bright, including the target.

**It is trained on what we want.** The loss is the detection strength of simulated objects after the whole chain: cleaning, weighting, shifting and adding, along real orbits.

### Four mistakes that shaped it

Earlier versions lost to PCA. These are the reasons, in the order they were found:

1. A fixed clip in the loss could be gamed: the model gained score without gaining depth.
2. The noise estimate could see the object, and turned it down.
3. The overall scale of the weights drifted, so the later 5σ clip cut real signal.
4. Training objects were added after background removal. Background removal and PCA leave only about 53% of an object's light, and the model was never charged for that. Adding objects to the **raw** images raised the surviving light to about 67 to 70%, and gave the jump in depth.

A latent-prediction loss in the style of JEPA is implemented (`--jepa`) but the released models do not use it.

## The earlier model

Stage 1, a temporal H-Net, came first and is kept in [`src/faintline/stage1`](../src/faintline/stage1) as a benchmark row. It adds nothing once PCA is in place. See [BENCHMARKS.md](BENCHMARKS.md).

## Comparison methods (2026-12-25)

Code in `src/faintline/counterfactual/` and `scripts/evaluate_counterfactual.py`. Results: [BENCHMARKS.md](BENCHMARKS.md). All of them feed the same shift-and-stack search.

**Causal pixel model.** What would a pixel have shown with no object in it? The telescope's state in each frame is read
from star pixels in the other half of a 32 px checkerboard, each pixel's response to that state is a ridge regression
fitted on other times, and a clipped running mean removes drift that belongs to one pixel. No training.

**Blind-spot denoiser.** A U-Net built from half-plane convolutions (Laine et al. 2019) reads seven frames around a pixel
and the star field, never the 7 x 7 core, and predicts what is left in the pixel and how noisy it is. It is trained by
the Gaussian likelihood of raw pixels, without labels.

**Refiner, trained through the search.** The same network placed on the maps of the released world model, starting
exactly equal to it, and trained with simulated objects stacked through the search.

**Running-template difference and KBMOD-style.** Classical difference imaging: a moving average per pixel, or a static
median template with sigma-G clipping of the stacked values.
