"""CLI for the thesis experiments. Inputs are always kept outside the repository."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = {
    "bounds": ["transfer.py"],
    "appendix": ["run.py"],
    "cross": ["cross.py", "analyze.py", "sensitivity.py", "verify.py"],
}


def synthetic(target):
    """Create smooth synthetic arrays with no physical meaning, exclusively for smoke tests."""
    rng = np.random.default_rng(7)
    u = np.arange(2, 102, dtype=float) * 1e-5
    phase = np.linspace(0, 2, 100)[:, None]
    features = np.sin(phase * np.arange(1, 38) + rng.uniform(0, 3, 37))
    velocity = np.stack([1 + 0.09 * (features @ rng.normal(size=(37, 128)))
                         for _ in range(3)])[:, :, :, None]
    np.savez(target, mu=u, ids=[70, 150, 161], times=[6.99, 14.99, 16.09], velocity=velocity)


def validate(path):
    with np.load(path, allow_pickle=False) as f:
        if not {"mu","ids","times","velocity"}.issubset(f.files):
            raise ValueError("Missing mu, ids, times or velocity")
        v, mu = f["velocity"], f["mu"]
        if mu.shape != (100,) or not np.all(np.diff(mu) > 0) or not np.all(mu>0):
            raise ValueError("Expected 100 positive viscosities in strictly increasing order")
        if list(f["ids"]) != [70, 150, 161] or f["times"].shape != (3,):
            raise ValueError("Expected three snapshots in order 70, 150, 161")
        if v.ndim != 4 or v.shape[:2] != (3, 100) or v.shape[2] < 25 or v.shape[3] < 1:
            raise ValueError("Expected velocity shape (3,100,nodes,components)")
        if not all(np.isfinite(a).all() for a in [mu,v,f["times"]]):
            raise ValueError("Non-finite values in inputs")


def execute(task, path, folder):
    validate(path)
    env = dict(os.environ, ROM_DATA=str(path), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for script in TASKS[task]:
        subprocess.run([sys.executable, str(ROOT/"src"/script)], cwd=folder, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--data", type=Path)
    parser.add_argument("--task", choices=TASKS, default="bounds")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.demo:
        if args.task!="bounds" or args.out:
            parser.error("Use --demo alone")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"synthetic.npz"
            synthetic(path)
            print("SYNTHETIC TEST ONLY. These are not thesis results.", flush=True)
            execute("bounds",path,Path(d))
            print("DEMO OK | 98 synthetic test points")
        return
    if not args.out or not args.data.is_file():
        parser.error("Specify an existing input file with --data and a new folder with --out")
    path, folder = args.data.resolve(), args.out.resolve()
    if ROOT in folder.parents or ROOT==folder:
        parser.error("Choose a new output folder outside this repository")
    folder.mkdir(exist_ok=False,parents=True)
    execute(args.task,path,folder)
    print("Results:",folder)


if __name__ == "__main__":
    main()
