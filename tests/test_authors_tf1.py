"""scripts/authors_tf1.py: the authors' Burgers.py over 20 seeds. These checks need no TensorFlow."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from scripts import authors_tf1 as at

FAKE = "import numpy as np\nnp.random.seed(1234)\ntf.set_random_seed(1234)\nx = 1234\n"


def test_only_the_two_seed_lines_change():
    out = at.seeded_source(FAKE, 7)
    changed = [(a, b) for a, b in zip(FAKE.splitlines(), out.splitlines()) if a != b]
    assert changed == [("np.random.seed(1234)", "np.random.seed(7)"),
                       ("tf.set_random_seed(1234)", "tf.set_random_seed(7)")]
    with pytest.raises(ValueError):
        at.seeded_source(FAKE.replace("tf.set_random_seed(1234)\n", ""), 7)
    with pytest.raises(ValueError):
        at.seeded_source(FAKE + "np.random.seed(1234)\n", 7)


def test_the_layout_has_the_paths_burgers_py_reads(tmp_path):
    mat = tmp_path / "file.mat"
    mat.write_bytes(b"data")
    script = at.layout(tmp_path / "root", FAKE, mat)
    here = script.parent
    assert here.name == "continuous_time_inference (Burgers)"
    assert (here / ".." / "Data" / "burgers_shock.mat").read_bytes() == b"data"
    stub = here / ".." / ".." / "Utilities" / "plotting.py"
    spec = importlib.util.spec_from_file_location("plotting_stub", stub)
    plotting = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plotting)
    fig, ax = plotting.newfig(1.0, 1.1)
    assert ax.figure is fig
    assert plotting.savefig("anything") is None
    assert script.read_bytes() == FAKE.encode()


def test_a_different_burgers_py_is_refused(tmp_path):
    other = tmp_path / "Burgers.py"
    other.write_text(FAKE)
    with pytest.raises(ValueError, match="declared"):
        at.run_one(0, other, out=tmp_path / "out")


def test_stop_messages_of_both_l_bfgs_b_versions():
    assert at.stop_kind("CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH") == "ftol"
    assert at.stop_kind("CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH") == "ftol"
    assert at.stop_kind("CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL") == "gtol"
    assert at.stop_kind("CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL") == "gtol"


def test_the_workers_cover_every_seed_once():
    seeds = sorted(s for w in range(1, 5) for s in at.assigned(w, 4))
    assert seeds == sorted(at.SEEDS + [at.AUTHORS_SEED])


def test_exact_intervals_match_the_port():
    assert at.clopper_pearson(20, 20) == pytest.approx([0.8315665290169146, 1.0])
    assert at.clopper_pearson(0, 20) == pytest.approx([0.0, 0.16843347098308528])


def test_summarize_reads_the_declared_test():
    rng = np.random.default_rng(0)
    port = list(np.exp(rng.normal(np.log(2e-3), 0.5, 20)))

    def runs(errors):
        return {s: {"relative_l2_error": float(e), "stop": "CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH",
                    "n_evals": 5000} for s, e in zip(at.SEEDS, errors)}

    same = at.summarize(runs(np.exp(rng.normal(np.log(2e-3), 0.5, 20))), port)
    assert same["p"] > 0.05 and same["reading"].startswith("no evidence")
    assert same["prediction"]["holds"] == (same["runs at or below the paper"] <= 3)
    lower = at.summarize(runs(np.linspace(3e-4, 9e-4, 20)), port)
    assert lower["p"] <= 0.05 and lower["reading"].endswith("lowers the error")
    assert lower["runs at or below the paper"] == int((np.linspace(3e-4, 9e-4, 20) <= 6.7e-4).sum())
    assert not lower["prediction"]["holds"]
    higher = at.summarize(runs(np.linspace(1e-2, 5e-2, 20)), port)
    assert higher["reading"] == "the authors' code does worse than the port"
    partial = runs(port)
    del partial[3]
    assert at.summarize(partial, port)["p"] is None
