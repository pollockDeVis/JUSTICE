#!/usr/bin/env python3
"""Convergence of the joint runs of one game: hypervolume and epsilon indicator over
evaluations, from the island snapshots of 02_joint/seed_*/mm_intermediate (folder or zip).

The optimization archives are not shipped. Its output for the paper is in
data/moma_paper/input/<experiment>/convergence. Build the C library once, in analysis/:
    gcc -O3 -march=native -fopenmp -shared -fPIC moma_hypervolume_metrics.c -o libmetrics.so

    python analysis/moma_hypervolume.py --run <run folder> [--every 20000] [--samples 200000]
        [--seeds 66 555] [--max-nfe N] [--lib libmetrics.so] [--out DIR]

Method (the same as the g0 check of 18 Dec): at each checkpoint the five islands'
snapshots of one seed are merged and reduced to the non-dominated set (welfares
maximised, fraction minimised; welfares are flipped so everything is minimised).
Objectives are scaled by the min and max of 03_reference/reference_set.csv. HV is a
Monte Carlo estimate in the unit box (reference point 1,...,1; the same samples for
every checkpoint and seed). eps is the additive epsilon indicator of the checkpoint set
to the final merged front (03_reference/front.csv). Writes metrics_seed<S>.csv and
the non-dominated sets as obj_seed<S>_<nfe>.csv.gz into <run>/07_convergence_check.
Also each island on its own (same scaling and samples): metrics_islands_seed<S>.csv
(--no-islands skips it, --islands-only skips the merged curve).
"""
import argparse
import ctypes
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OBJ = [
    "macro_welfare_R5ASIA",
    "macro_welfare_R5LAM",
    "macro_welfare_R5MAF",
    "macro_welfare_R5OECD",
    "macro_welfare_R5REF",
    "fraction_above_threshold",
]
D = len(OBJ)
FLIP = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 1.0])  # welfares are maximised


def load_lib(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.nondominated.argtypes = [dp, ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte)]
    lib.nondominated.restype = ctypes.c_int
    lib.hv_count.argtypes = [dp, ctypes.c_int, dp, ctypes.c_long]
    lib.hv_count.restype = ctypes.c_long
    lib.eps_indicator.argtypes = [dp, ctypes.c_int, dp, ctypes.c_int]
    lib.eps_indicator.restype = ctypes.c_double
    return lib


def ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def nondominated(lib, x):
    """Non-dominated rows of x (n x D, minimised), as a new array."""
    x = np.ascontiguousarray(x[np.lexsort(x.T[::-1])])
    keep = np.zeros(len(x), dtype=np.uint8)
    lib.nondominated(ptr(x), len(x), keep.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    return np.ascontiguousarray(x[keep.astype(bool)])


def hypervolume(lib, pts, samples):
    """Share of the samples dominated by pts, and its standard error."""
    vol = np.prod(np.clip(1.0 - pts, 0.0, None), axis=1)
    pts = np.ascontiguousarray(pts[np.argsort(-vol)])
    c = lib.hv_count(ptr(pts), len(pts), ptr(samples), len(samples))
    p = c / len(samples)
    return p, float(np.sqrt(p * (1 - p) / len(samples)))


class Snapshots:
    """island snapshot files of one seed, from the folder or from the zip."""

    def __init__(self, seed_dir):
        self.dir = Path(seed_dir) / "mm_intermediate"
        zp = Path(seed_dir) / "mm_intermediate.zip"
        self.zip = zipfile.ZipFile(zp) if not self.dir.is_dir() and zp.exists() else None
        if not self.dir.is_dir() and self.zip is None:
            raise FileNotFoundError(f"no mm_intermediate folder or zip in {seed_dir}")

    def islands(self):
        if self.zip is None:
            return sorted(int(p.name.split("_")[1]) for p in self.dir.glob("mm_*"))
        names = {n.split("/")[1] for n in self.zip.namelist() if n.startswith("mm_intermediate/mm_")}
        return sorted(int(n.split("_")[1]) for n in names)

    def read(self, island, nfe):
        rel = f"mm_{island}/{nfe}.csv"
        if self.zip is None:
            return pd.read_csv(self.dir / rel, usecols=OBJ)[OBJ]
        with self.zip.open(f"mm_intermediate/{rel}") as f:
            return pd.read_csv(f, usecols=OBJ)[OBJ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--every", type=int, default=20000)
    ap.add_argument("--samples", type=int, default=200000)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--max-nfe", type=int)
    ap.add_argument("--only", type=int, nargs="*", help="only these checkpoints (test)")
    ap.add_argument("--lib", default=str(Path(__file__).resolve().parent / "libmetrics.so"))
    ap.add_argument("--out")
    ap.add_argument("--no-islands", action="store_true", help="skip the per-island curves")
    ap.add_argument("--islands-only", action="store_true", help="only the per-island curves")
    a = ap.parse_args()

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    seeds = a.seeds or cfg["game"]["seeds"]
    top = a.max_nfe or cfg["game"]["nfe_per_island"]
    out = Path(a.out) if a.out else run / "07_convergence_check"
    out.mkdir(parents=True, exist_ok=True)
    lib = load_lib(a.lib)

    ref = pd.read_csv(run / "03_reference/reference_set.csv", usecols=OBJ)[OBJ].to_numpy() * FLIP
    lo, hi = ref.min(axis=0), ref.max(axis=0)
    del ref

    def scale(df):
        return np.ascontiguousarray((df[OBJ].to_numpy() * FLIP - lo) / (hi - lo))

    front = scale(pd.read_csv(run / "03_reference/front.csv", usecols=OBJ))
    samples = np.ascontiguousarray(np.random.default_rng(0).random((a.samples, D)))

    checkpoints = a.only or list(range(a.every, top + 1, a.every))
    for seed in seeds:
        snaps = Snapshots(run / "02_joint" / f"seed_{seed}")
        islands = snaps.islands()
        rows, isl_rows = [], []
        for nfe in checkpoints:
            parts = [snaps.read(i, nfe) for i in islands]
            raw = sum(len(p) for p in parts)
            if not a.no_islands:  # each island on its own, same scaling and samples
                for i, p in zip(islands, parts):
                    ip = nondominated(lib, scale(p))
                    ihv, ise = hypervolume(lib, ip, samples)
                    isl_rows.append(dict(seed=seed, island=i, evals=nfe, raw=len(p), nondom=len(ip),
                                         hv=ihv, hv_se=ise, min_fraction=float(p["fraction_above_threshold"].min())))
                print(f"seed {seed} nfe {nfe} islands hv:",
                      [round(r["hv"], 4) for r in isl_rows[-len(islands):]], flush=True)
            if a.islands_only:
                continue
            merged = pd.concat(parts, ignore_index=True)
            pts = nondominated(lib, scale(merged))
            hv, se = hypervolume(lib, pts, samples)
            eps = lib.eps_indicator(ptr(pts), len(pts), ptr(front), len(front))
            minfrac = float(merged["fraction_above_threshold"].min())
            rows.append(dict(seed=seed, evals=nfe, raw=raw, nondom=len(pts), hv=hv,
                             hv_se=se, eps=eps, min_fraction=minfrac))
            keep = pts * (hi - lo) + lo  # back to the original units, welfares flipped
            keep = pd.DataFrame(keep * FLIP, columns=OBJ)
            keep.to_csv(out / f"obj_seed{seed}_{nfe}.csv.gz", index=False)
            print(rows[-1], flush=True)
        sfx = "_test" if a.only else ""
        if rows:
            pd.DataFrame(rows).to_csv(out / f"metrics_seed{seed}{sfx}.csv", index=False)
        if isl_rows:
            pd.DataFrame(isl_rows).to_csv(out / f"metrics_islands_seed{seed}{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
