"""The JEM seam: `run` the studies tests/seam_jem_{nat,at} (tiny spirals, JEM sized
to d4r3, beta 0 and 0.75, AT warm from NAT) and pin their results.csv rows.

Pinned at Phase 6 (D69-D72), when JEM joined the pipeline; later phases keep them
or change them on purpose, as the MPS seam (tests/e2e/test_pipeline.py). The AT
rows were re-pinned at cw = 0 (D91; the seam ran at cw = 0.5 before), and the
analysis rows at D149 (PGD is BarePGD with 2 restarts: `rob` holds, detection and
purification score its examples; JOINT_PGD kept on here to pin its path). The AT
row at beta 0.75 was re-pinned at D161: selection starts at epoch 4 of its 4
(SELECT_FROM), where it picked epoch 2 before. Both beta 0.75 rows were re-pinned at
D163 (the validation chain refines until its log Z estimate stops rising): NAT now
selects epoch 5, so its model and analysis rows move; AT keeps its epoch-4 model and
only `objective/valid` moves (0.350695 before). Both beta 0.75 rows were re-pinned with
the JEM's repair: chains restart, log Z of the validation comes from annealed importance
sampling (core/jem/partition.py), and the energy penalty is relative to L_gen.
"""
import csv

import pytest

STUDIES = {"nat": "tests/seam_jem_nat", "at": "tests/seam_jem_at"}
LOSS_TOL = 1e-3
RATE_TOL = 0.02

EXPECTED = {
    ("nat", 0.0): {"objective/valid": 0.546472, "acc/test": 0.72, "loss_dis/test": 0.523113,
                   "rob/test/0.1": 0.62, "rob_joint/test/0.1": 0.62, "detect/test/0.1/q5": 0.01,
                   "purify/test/0.1/d0.1": 0.64, "purify_sgld/test/0.1/k2": 0.60,
                   "purify_sgld/test/0/k1": 0.64},
    ("nat", 0.75): {"objective/valid": 0.628559, "acc/test": 0.71, "loss_dis/test": 0.523157,
                   "rob/test/0.1": 0.63, "rob_joint/test/0.1": 0.64, "detect/test/0.1/q5": 0.02,
                   "purify/test/0.1/d0.1": 0.68, "purify_sgld/test/0.1/k2": 0.58,
                   "purify_sgld/test/0/k1": 0.60},
    ("at", 0.0): {"objective/valid": 0.737107, "acc/test": 0.71, "loss_dis/test": 0.578934,
                  "rob/test/0.1": 0.6, "rob_joint/test/0.1": 0.6, "detect/test/0.1/q5": 0.03,
                  "purify/test/0.1/d0.1": 0.67, "purify_sgld/test/0.1/k2": 0.54,
                  "purify_sgld/test/0/k1": 0.62},
    ("at", 0.75): {"objective/valid": 0.693115, "acc/test": 0.72, "loss_dis/test": 0.536474,
                  "rob/test/0.1": 0.60, "rob_joint/test/0.1": 0.60, "detect/test/0.1/q5": 0.02,
                  "purify/test/0.1/d0.1": 0.66, "purify_sgld/test/0.1/k2": 0.56,
                  "purify_sgld/test/0/k1": 0.64},
}


@pytest.fixture(scope="module")
def rows(seam):
    out = {}
    for regime, study in STUDIES.items():   # AT is warm: NAT first
        root = seam(study)
        with open(root / "outputs" / study / "results.csv") as f:
            for row in csv.DictReader(f):
                out[(regime, float(row["beta"]))] = row
    return out


@pytest.mark.slow
def test_jem_rows(rows):
    assert set(rows) == set(EXPECTED)
    row = rows[("nat", 0.0)]
    assert row["model"] == "jem" and row["embedding"] == "raw"
    assert "loss_x/test" not in row          # no exact log Z for JEM
    assert not any(k.startswith("purify_gibbs") for k in row)


@pytest.mark.slow
@pytest.mark.parametrize("run,metric", [(r, m) for r, ms in EXPECTED.items() for m in ms])
def test_jem_pinned(rows, run, metric):
    got, want = float(rows[run][metric]), EXPECTED[run][metric]
    if "loss" in metric or "objective" in metric:
        assert got == pytest.approx(want, rel=LOSS_TOL)
    else:
        assert got == pytest.approx(want, abs=RATE_TOL)
