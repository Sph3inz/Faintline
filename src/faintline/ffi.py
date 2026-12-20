"""Build 2-hour image cubes from the public TESS archive.

Streams the calibrated full-frame images of one CCD and sector, averages every four 30-minute frames, and writes
cube.npy (T, 2048, 2048), meta.json (times) and wcs_mid.hdr (sky coordinates of a frame near mid-sector).
"""

from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ARCHIVE = "https://stpubdata.s3.amazonaws.com"
CATALOGUES = {
    "Distant.txt": "https://www.minorplanetcenter.net/iau/MPCORB/Distant.txt",
    "MPCORB.DAT.gz": "https://www.minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz",
}
SIDE = 2048
FIRST_COLUMN = 44
AT_ONCE = 16

Frame = tuple[np.ndarray, dict]


def list_frames(sector: int, cam: int, ccd: int) -> list[str]:
    """Archive keys of every calibrated frame, in time order."""
    space = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    query = {"list-type": "2", "prefix": f"tess/public/ffi/s{sector:04d}/", "max-keys": "1000"}
    keys: list[str] = []
    while True:
        with urllib.request.urlopen(f"{ARCHIVE}/?{urllib.parse.urlencode(query)}", timeout=60) as r:
            page = ET.fromstring(r.read())
        names = (e.text or "" for e in page.findall(".//s3:Key", space))
        keys += [k for k in names if f"/{cam}-{ccd}/" in k and k.endswith("_ffic.fits")]
        token = page.findtext("s3:NextContinuationToken", namespaces=space)
        if not token:
            return sorted(keys)
        query["continuation-token"] = token


def fetch_frame(key: str) -> Frame | None:
    """Science pixels and header facts of one frame, or None if it cannot be read after four attempts."""
    from astropy.io import fits

    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{ARCHIVE}/{key}", timeout=90) as r:
                raw = r.read()
            with fits.open(io.BytesIO(raw), memmap=False) as hdus:
                h = hdus[1].header
                image = np.asarray(hdus[1].data[:SIDE, FIRST_COLUMN : FIRST_COLUMN + SIDE], dtype=np.float32)
                start, stop = float(h["TSTART"]), float(h["TSTOP"])
                facts = dict(start=start, stop=stop, zero=float(h["BJDREFI"]), quality=int(h.get("DQUALITY", 0)))
                return image, facts | dict(wcs=h.tostring(sep="\n"))
        except (OSError, KeyError, TypeError) as e:
            problem = e
            time.sleep(2.0 * 2**attempt)
    print(f"skipped {key}: {problem}", flush=True)
    return None


def coadd(frames: Iterable[Frame | None], size: int = 4) -> Iterator[Frame]:
    """Average every `size` readable frames in a row."""
    group: list[Frame] = []
    for frame in frames:
        if frame is None or np.isfinite(frame[0]).mean() <= 0.95:
            continue
        group.append((np.nan_to_num(frame[0], nan=0.0), frame[1]))
        if len(group) == size:
            first, last = group[0][1], group[-1][1]
            quality = int(np.bitwise_or.reduce([f["quality"] for _, f in group]))
            middle = first["zero"] + 0.5 * (first["start"] + last["stop"])
            facts = dict(tstart=first["start"], tstop=last["stop"], tmid_bjd=middle, n_raw=size, dquality_or=quality)
            yield np.mean([i for i, _ in group], axis=0, dtype=np.float32), facts
            group = []


def build_cube(keys: list[str], out: Path, size: int = 4, fetch: Callable[[str], Frame | None] = fetch_frame) -> dict:
    """Write cube.npy, meta.json and wcs_mid.hdr to `out`. Returns the metadata."""
    if len(keys) < size:
        raise ValueError(f"need at least {size} frames, got {len(keys)}")
    out.mkdir(parents=True, exist_ok=True)
    header: list[str] = []

    def stream() -> Iterator[Frame | None]:
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(keys), AT_ONCE):
                for frame in pool.map(fetch, keys[i : i + AT_ONCE]):
                    if frame is not None and not header and i + AT_ONCE > len(keys) // 2:
                        header.append(frame[1]["wcs"])
                    yield frame
                print(f"{min(i + AT_ONCE, len(keys))} of {len(keys)} frames", flush=True)

    # a raw file grows as frames arrive, so the final length need not be known
    facts, part = [], out / "cube.part"
    with part.open("wb") as f:
        for image, info in coadd(stream(), size):
            f.write(image.tobytes())
            facts.append(dict(idx=len(facts), **info))
    if not facts or not header:
        raise RuntimeError("no readable frames")
    shape = (len(facts), *image.shape)
    source = np.memmap(part, np.float32, "r", shape=shape)
    cube = np.lib.format.open_memmap(out / "cube.npy", "w+", np.float32, shape)
    for i in range(0, len(facts), 32):
        cube[i : i + 32] = source[i : i + 32]
    cube.flush()
    del cube, source
    part.unlink()
    meta = dict(bin_n=size, raw_frames=len(keys), coadds=len(facts), shape=list(shape), dtype="float32", frames=facts)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "wcs_mid.hdr").write_text(header[0], encoding="utf-8")
    return meta


def download_catalogues(folder: Path) -> None:
    """Minor Planet Center orbit files, used to recognise known objects."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in CATALOGUES.items():
        request = urllib.request.Request(url, headers={"User-Agent": "faintline"})
        with urllib.request.urlopen(request, timeout=120) as r:
            (folder / name).write_bytes(r.read())
        print("saved", folder / name, flush=True)
