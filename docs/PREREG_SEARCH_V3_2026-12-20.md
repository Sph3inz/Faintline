# Pre-registration: search v3 on the held-out CCD (2026-12-20)

Written after tuning on `s007-c1-4`, `s013-c1-4`, `s018-c1-4`, `s019-c1-3` and before search v3 was run on
`tess-s019-c1-4`.

| Item | Frozen value |
|---|---|
| Config | `n_pca=10 med_max=2000 mad_max=40`, other `search.Config` defaults |
| Tracks | bound orbits at 28-80 AU, greedy cover, tolerance 0.6 px |
| Detection | z >= 6.5 and the four-quarter flux test |
| False alarms | count in the mirrored (prograde) search of the same cube |
| Injections | 400, magnitude 18.5-22.5, seed 2027, anywhere on the CCD (masked areas count as misses) |
| Runs | one per arm: pca10 (primary), base (no PCA), hnet, hnetpca |

Pass criteria for the primary arm:

1. 2003 VS2, Chaos and 2010 WD81 are all found blind (whole track within 3 px rms of JPL).
2. Known-track depth (5 sigma, 50%) >= 21.0.
3. At most 3 false alarms.

Also reported, with no pass mark: blind depth at z >= 6.5, the other slow TNOs, and all other arms.

Known limits: this CCD was used earlier to select the H-Net checkpoint (which favours the H-Net arms), and its
JPL tracks were used to check track geometry (shape only, no flux). Injected magnitudes are in the TESS band;
JPL magnitudes are V, and TNOs are redder, so a real object looks brighter than an injection of the same number.

## Deviation log

**Run 1 (as frozen): FAIL.** 0 of 3 targets found in the forward search, 4 "false alarms" (limit 3). Known-track depth 21.33.
Cause: `earth_helio_ecl`, inherited from the legacy code, returned the Sun's geocentric position, so the orbit sampler
placed the observer on the wrong side of the Sun and the forward grid ran prograde. The mirrored control was the true
retrograde search, and its top three hits were VS2 (z 29.7), Chaos (9.7) and WD81 (7.4).

**Run 2 (written down before launch):** same config, threshold, seed and criteria. The only change is the sign in
`earth_helio_ecl`, checked against astropy. This run is NOT blind: run 1 already showed that the three targets are
recoverable and roughly where the count lands. It confirms the repaired pipeline; it is not a fresh held-out test.
The development CCDs are rerun with the same fix.
