"""How accurate are catalogue positions of bright known objects in our cubes?

    python scripts/studies/catalogue_accuracy.py <slug> ...

Stacks each object along its predicted track and finds how far off the light really is. Decides the mask radius.
"""

from __future__ import annotations

import gzip
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from faintline import search as S
from faintline.config import load_paths
from faintline.data import find_catalogue, load_ccd
from faintline.physics import kepler_ra_dec, parse_mpc_lines

OUT = load_paths().work_root

CACHE = OUT / "mpc_elements.npz"


def parse(L):
    return parse_mpc_lines(L, max_n=10**9)


if __name__ == "__main__":
    if not CACHE.exists():
        L = gzip.open(find_catalogue("MPCORB.DAT.gz"), "rt", errors="ignore").read().splitlines()
        with ProcessPoolExecutor(10) as p:
            R = [r for r in p.map(parse, [L[k : k + 20000] for k in range(0, len(L), 20000)]) if r[0]]
        np.savez(
            CACHE,
            name=np.concatenate([np.array(r[0], dtype="U24") for r in R]),
            el=np.stack([np.concatenate([r[i] for r in R]).astype("f8") for i in range(1, 9)]),
        )
    c = np.load(CACHE)
    name, (H, ep, M, w, o, inc, e, a) = c["name"], c["el"]
    print("objects", len(name), flush=True)
    for slug in sys.argv[1:]:
        x, b, t, s2p, p2s = load_ccd(slug)
        mid = np.interp(0, t, b)
        ok = H < 18
        ra, dec, rh, d = kepler_ra_dec(a[ok], e[ok], inc[ok], o[ok], w[ok], M[ok], ep[ok], np.array([mid]))
        V = H[ok] + 5 * np.log10(rh[:, 0] * d[:, 0])
        r0, d0 = p2s(1024, 1024)
        near = np.flatnonzero(
            (np.hypot(((ra[:, 0] - r0 + 180) % 360 - 180) * np.cos(np.radians(d0)), dec[:, 0] - d0) < 12) & (V < 18.0)
        )
        q = np.flatnonzero(ok)[near]
        ra, dec, *_ = kepler_ra_dec(a[q], e[q], inc[q], o[q], w[q], M[q], ep[q], b)
        res = []
        cube = x.numpy()
        for i in range(len(q)):
            X, Y = s2p(ra[i], dec[i])
            ins = np.flatnonzero((X > 45) & (X < 2002) & (Y > 45) & (Y < 2002))
            if len(ins) < 60:
                continue
            ins = ins[:: max(1, len(ins) // 60)]
            st = []
            for k in ins:
                xi, yi = int(round(float(X[k]))), int(round(float(Y[k])))
                j = [max(0, k - 12), min(len(t) - 1, k + 12)]
                box = (slice(yi - 40, yi + 41), slice(xi - 40, xi + 41))
                st.append(cube[(k, *box)] - 0.5 * (cube[(j[0], *box)] + cube[(j[1], *box)]))
            s = torch.tensor(np.median(st, 0))[None, None]
            s = torch.nn.functional.conv2d(s, S.psf_kernel("cpu"), padding=2)[0, 0].numpy()
            sd = 1.4826 * np.median(abs(s - np.median(s)))
            p = np.unravel_index(s.argmax(), s.shape)
            res.append(
                (
                    name[q[i]],
                    round(float(V[near[i]]), 1),
                    round(float(np.hypot(p[0] - 40, p[1] - 40)), 1),
                    round(float(s.max() / sd), 1),
                )
            )
        good = [r for r in res if r[3] > 8]
        off = np.array([r[2] for r in good])
        print(
            slug,
            "V<18 tested",
            len(res),
            "clearly seen",
            len(good),
            "offset px 50/90/100%",
            np.percentile(off, [50, 90, 100]).round(1).tolist() if len(off) else None,
            "within 5 px",
            float(np.mean(off < 5).round(2)) if len(off) else None,
            good[:6],
            flush=True,
        )
    print("DONE")
