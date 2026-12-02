"""The authors' own code for the Burgers benchmark, over 20 seeds (Section 9.6).

Declared here on 2026-12-02, before any run.

Question. With the authors' optimizer, options and precision, the float32 port reaches the
published 6.7e-4 in 0 of 20 seeds and stays above 1e-3 in all 20 (Section 9.4). Whether that gap
is chance or a remaining difference of implementation (TensorFlow 1's rounding, its random
streams for the initial weights, pyDOE's Latin hypercube) is settled by running the authors' code
itself over as many seeds.

What runs. Burgers.py from maziarraissi/PINNs (appendix/continuous_time_inference (Burgers)/,
SHA-256 56e081ec...5bca), executed as the main script in the layout it expects
(../Data/burgers_shock.mat, ../../Utilities/plotting.py), with two changes:
- the seed: np.random.seed(1234) and tf.set_random_seed(1234) take the run's seed;
- Utilities/plotting.py, which sets a LaTeX backend, is a stub whose newfig opens a plain figure.
  Burgers.py draws its figure after the error is computed and does not save it (its savefig is
  commented out), so the stub changes no number.
Around the code, without changing what it computes: one process per seed; every TensorFlow
session gets two intra-op threads and one inter-op thread (the port's runs used two threads,
Section 9.6); scipy.optimize.minimize is wrapped to record its result (stopping message,
iterations, evaluations, final loss and gradient). The error is the script's own error_u,
against the authors' file, which agrees with Cole-Hopf to 3.1e-12 (Section 9.6).
Environment: Python 3.7, TensorFlow 1.15.5, NumPy 1.18.5, SciPy 1.7.3 (L-BFGS-B in its Fortran
original), pyDOE 0.3.8, on the CPU.

Fixed here:
- Seeds 0-19.
- Primary test: two-sided Mann-Whitney U, exact, of the 20 relative L2 errors against the 20
  float32 errors of the port (results/raissi_repro.json); alpha = 0.05.
- Reading: if p <= 0.05 and the authors' median is lower, a difference of implementation remains
  and lowers the error; if p <= 0.05 and it is higher, the authors' code does worse than the
  port; if p > 0.05, there is no evidence that the port and the authors' code differ, and the
  published value is as rare under the authors' code as the count of its runs at or below
  6.7e-4 says.
- Prediction: p > 0.05, with at most 3 of the 20 runs at or below 6.7e-4.

Reported, counting for nothing: the runs above 1e-3 and at or below 6.7e-4, with exact 95 %
intervals and Fisher's exact test of each count against the port's; the median error and its
quartiles; the stopping messages; the median number of loss evaluations; the authors' own seed,
1234, as a 21st run.

Each run is saved to results/authors_tf1/seed_<s>.json as it finishes, and a rerun skips the
seeds already saved.

Usage (the runs need Python 3.7 and TensorFlow 1.15; the summary needs only NumPy and SciPy):
    python -m scripts.authors_tf1 --burgers path/to/Burgers.py --worker 1 --of 4 --threads 2
    python -m scripts.authors_tf1 --burgers path/to/Burgers.py --seed 0      # one run
    python -m scripts.authors_tf1 --summarize                                 # -> results/authors_tf1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BURGERS_SHA256 = "56e081ec781ae935d5745a6cde7ed01a2e8d5406528ed89f62afad4db79f5bca"
MAT_SHA256 = "f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf"
SEED_LINES = ("np.random.seed(1234)", "tf.set_random_seed(1234)")
SEEDS = list(range(20))
AUTHORS_SEED = 1234
PAPER_ERROR, THRESHOLD = 6.7e-4, 1e-3
ALPHA = 0.05
MAX_AT_PAPER = 3
OUT = Path("results/authors_tf1")
SUMMARY = Path("results/authors_tf1.json")
PORT = Path("results/raissi_repro.json")
MAT = Path("results/burgers_shock.mat")

PLOTTING_STUB = '''"""Stands in for the authors' Utilities/plotting.py, which sets a LaTeX backend. Burgers.py
draws its figure after the error is computed and does not save it, so only newfig is called."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def newfig(width, nplots=1):
    fig = plt.figure(figsize=(6.0 * width, 6.0 * width * 0.618 * nplots))
    return fig, fig.add_subplot(111)


def savefig(filename, crop=True):
    pass
'''


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seeded_source(source: str, seed: int) -> str:
    """Burgers.py with its two seed lines set to ``seed``, and nothing else changed."""
    for line in SEED_LINES:
        if source.count(line) != 1:
            raise ValueError("expected exactly one %r in Burgers.py" % line)
    return (source.replace("np.random.seed(1234)", "np.random.seed(%d)" % seed)
            .replace("tf.set_random_seed(1234)", "tf.set_random_seed(%d)" % seed))


def layout(root: Path, source: str, mat: Path) -> Path:
    """The folders Burgers.py expects around it: ../Data/burgers_shock.mat and
    ../../Utilities/plotting.py. Returns the path of the script."""
    here = root / "appendix" / "continuous_time_inference (Burgers)"
    here.mkdir(parents=True)
    (root / "appendix" / "Data").mkdir()
    (root / "Utilities").mkdir()
    shutil.copyfile(str(mat), str(root / "appendix" / "Data" / "burgers_shock.mat"))
    (root / "Utilities" / "plotting.py").write_text(PLOTTING_STUB, encoding="utf-8")
    script = here / "Burgers.py"
    script.write_bytes(source.encode("utf-8"))
    return script


def stop_kind(message: str) -> str:
    """'ftol' or 'gtol' for L-BFGS-B's two convergence messages (Fortran or C wording)."""
    m = message.upper().replace("_", " ")
    if "REDUCTION OF F" in m:
        return "ftol"
    if "PROJECTED GRADIENT" in m:
        return "gtol"
    return message


def run_one(seed: int, burgers: Path, mat: Path = MAT, out: Path = OUT, threads: int = 2,
            max_evals: int | None = None) -> dict:
    """One run of the authors' script with ``seed``, in this process; saved to out/seed_<s>.json.
    ``max_evals`` cuts the optimizer's budget, for the plumbing check only (--smoke)."""
    path = Path(out) / ("seed_%d.json" % seed)
    if path.exists():
        return json.loads(path.read_text())
    raw = Path(burgers).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BURGERS_SHA256:
        raise ValueError("Burgers.py is not the file this run was declared on")
    if sha256(mat) != MAT_SHA256:
        raise ValueError("burgers_shock.mat is not the authors' file")
    os.environ["MPLBACKEND"] = "Agg"

    import runpy

    import scipy
    import scipy.optimize
    import tensorflow as tf

    recorded = {}
    minimize, config = scipy.optimize.minimize, tf.ConfigProto

    def recording_minimize(*args, **kwargs):
        if max_evals is not None:
            kwargs["options"] = dict(kwargs.get("options") or {}, maxiter=max_evals, maxfun=max_evals)
        res = minimize(*args, **kwargs)
        recorded["result"], recorded["options"] = res, kwargs.get("options")
        return res

    def with_threads(*args, **kwargs):
        kwargs.setdefault("intra_op_parallelism_threads", threads)
        kwargs.setdefault("inter_op_parallelism_threads", 1)
        recorded["threads applied"] = True
        return config(*args, **kwargs)

    root = Path(tempfile.mkdtemp(prefix="burgers_tf1_"))
    script = layout(root, seeded_source(raw.decode("utf-8"), seed), Path(mat).resolve())
    cwd, t0 = os.getcwd(), time.time()
    scipy.optimize.minimize, tf.ConfigProto = recording_minimize, with_threads
    try:
        os.chdir(str(script.parent))
        ns = runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(cwd)
        scipy.optimize.minimize, tf.ConfigProto = minimize, config
        shutil.rmtree(str(root), ignore_errors=True)
    res = recorded["result"]
    message = res.message.decode() if isinstance(res.message, bytes) else str(res.message)
    try:
        import importlib_metadata
        pydoe = importlib_metadata.version("pyDOE")
    except Exception:
        pydoe = None
    out_dict = {
        "seed": seed,
        "relative_l2_error": float(ns["error_u"]),
        "reference": "the authors' burgers_shock.mat (agrees with Cole-Hopf to 3.1e-12)",
        "final_loss": float(res.fun),
        "max_abs_grad": float(np.max(np.abs(res.jac))),
        "n_iter": int(res.nit),
        "n_evals": int(res.nfev),
        "stop": message,
        "training_seconds": float(ns["elapsed"]),
        "seconds": time.time() - t0,
        "threads": {"intra_op": threads, "inter_op": 1, "applied": bool(recorded.get("threads applied"))},
        "options": {k: (float(v) if isinstance(v, float) else v) for k, v in (recorded["options"] or {}).items()},
        "versions": {"python": sys.version.split()[0], "tensorflow": tf.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pyDOE": pydoe},
        "burgers_sha256": BURGERS_SHA256,
        "mat_sha256": MAT_SHA256,
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out_dict, indent=1))
    return out_dict


def assigned(worker: int, of: int) -> list:
    """The seeds of worker ``worker`` (1-based) out of ``of``: seeds 0-19, then the authors' 1234."""
    return (SEEDS + [AUTHORS_SEED])[worker - 1::of]


def run_worker(worker: int, of: int, burgers: Path, mat: Path, out: Path, threads: int) -> None:
    """One process per seed, so that no run depends on the ones before it in the same process."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in assigned(worker, of):
        if (out / ("seed_%d.json" % seed)).exists():
            print("seed %d: already saved" % seed, flush=True)
            continue
        cmd = [sys.executable, "-m", "scripts.authors_tf1", "--seed", str(seed), "--burgers", str(burgers),
               "--mat", str(mat), "--out", str(out), "--threads", str(threads)]
        t0 = time.time()
        with open(out / ("seed_%d.log" % seed), "w") as log, open(out / ("seed_%d.err.log" % seed), "w") as err:
            code = subprocess.call(cmd, stdout=log, stderr=err)
        if code == 0:
            r = json.loads((out / ("seed_%d.json" % seed)).read_text())
            print("seed %d: error %.3e, %d evaluations, %s, %.0f s"
                  % (seed, r["relative_l2_error"], r["n_evals"], stop_kind(r["stop"]), time.time() - t0), flush=True)
        else:
            print("seed %d: exit code %d" % (seed, code), flush=True)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> list:
    from scipy.stats import beta

    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def reading(p, median_authors: float, median_port: float) -> str:
    if p is None:
        return "not computable"
    if p <= ALPHA:
        if median_authors < median_port:
            return "a difference of implementation remains and lowers the error"
        return "the authors' code does worse than the port"
    return "no evidence that the port and the authors' code differ"


def summarize(runs: dict, port_errors: list) -> dict:
    """The declared test and everything reported with it. ``runs`` maps seed -> saved run."""
    from scipy.stats import fisher_exact, mannwhitneyu

    missing = [s for s in SEEDS if s not in runs]
    port = np.asarray(port_errors, dtype=float)
    res = {"seeds": SEEDS, "missing seeds": missing, "paper error": PAPER_ERROR, "threshold": THRESHOLD,
           "port float32 errors": port.tolist()}
    if missing or len(port) != len(SEEDS):
        res.update({"p": None, "reading": reading(None, 0, 0)})
        return res
    e = np.array([runs[s]["relative_l2_error"] for s in SEEDS])
    p = float(mannwhitneyu(e, port, alternative="two-sided", method="exact").pvalue)
    n = len(e)
    above, at = int((e > THRESHOLD).sum()), int((e <= PAPER_ERROR).sum())
    port_above, port_at = int((port > THRESHOLD).sum()), int((port <= PAPER_ERROR).sum())
    stops = {}
    for s in SEEDS:
        k = stop_kind(runs[s]["stop"])
        stops[k] = stops.get(k, 0) + 1
    res.update({
        "p": p,
        "reading": reading(p, float(np.median(e)), float(np.median(port))),
        "prediction": {"p > 0.05": p > ALPHA, "runs at or below the paper": at, "at most": MAX_AT_PAPER,
                       "holds": bool(p > ALPHA and at <= MAX_AT_PAPER)},
        "median": float(np.median(e)), "quartiles": np.quantile(e, [0.25, 0.75]).tolist(),
        "port median": float(np.median(port)), "port quartiles": np.quantile(port, [0.25, 0.75]).tolist(),
        "runs above the threshold": above, "ci95 above the threshold": clopper_pearson(above, n),
        "runs at or below the paper": at, "ci95 at or below the paper": clopper_pearson(at, n),
        "fisher above the threshold, against the port":
            float(fisher_exact([[above, n - above], [port_above, len(port) - port_above]])[1]),
        "fisher at or below the paper, against the port":
            float(fisher_exact([[at, n - at], [port_at, len(port) - port_at]])[1]),
        "best seed": int(SEEDS[int(np.argmin(e))]), "best": float(e.min()),
        "worst seed": int(SEEDS[int(np.argmax(e))]), "worst": float(e.max()),
        "stops": stops,
        "median evaluations": float(np.median([runs[s]["n_evals"] for s in SEEDS])),
        "authors' seed 1234": runs.get(AUTHORS_SEED, {}).get("relative_l2_error"),
        "errors": {str(s): runs[s]["relative_l2_error"] for s in SEEDS},
    })
    return res


def load_runs(out: Path = OUT) -> dict:
    runs = {}
    for f in sorted(Path(out).glob("seed_*.json")):
        r = json.loads(f.read_text())
        runs[int(r["seed"])] = r
    return runs


def port_errors(path: Path = PORT) -> list:
    runs = json.loads(Path(path).read_text())["float32"]["runs"]
    by_seed = {int(r["seed"]): r["relative_l2_error"] for r in runs}
    return [by_seed[s] for s in SEEDS if s in by_seed]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--burgers", type=Path, help="the authors' Burgers.py")
    ap.add_argument("--mat", type=Path, default=MAT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--worker", type=int)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--smoke", type=Path, help="plumbing check: seed 0, 5 evaluations, saved to this folder")
    a = ap.parse_args()
    if a.summarize:
        summary = summarize(load_runs(a.out), port_errors())
        SUMMARY.write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k not in ("errors", "port float32 errors")}, indent=1))
        print("[ok] %s" % SUMMARY)
    elif a.smoke is not None:
        r = run_one(0, a.burgers, a.mat, a.smoke, a.threads, max_evals=5)
        print(json.dumps(r, indent=1))
    elif a.seed is not None:
        r = run_one(a.seed, a.burgers, a.mat, a.out, a.threads)
        print("seed %d: error %.3e" % (a.seed, r["relative_l2_error"]))
    elif a.worker is not None:
        run_worker(a.worker, a.of, a.burgers, a.mat, a.out, a.threads)
    else:
        ap.print_help()
