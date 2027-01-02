"""bm4tc/pipeline/runs.py: names (D14), grids, hparams, run.json (D17), warm starts (D19)."""
import json
import shutil

import pytest
from omegaconf import DictConfig, OmegaConf

from bm4tc.pipeline import runs
from bm4tc.pipeline.runs import Cell, Job, RunConflict, Study, find_runs, parse_arch


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BM4TC_DATA_ROOT", str(tmp_path))
    return tmp_path


# ── names ───────────────────────────────────────────────────────────────────

def test_parse_arch():
    assert parse_arch("d3r40") == (3, 40)
    with pytest.raises(ValueError):
        parse_arch("d3r40c64")


@pytest.mark.parametrize("cell, name", [
    (Cell("legendre", "d3r40", 0.0), "legendre/d3r40/b0"),
    (Cell("legendre", "d3r40", 0.001), "legendre/d3r40/b0.001"),
    (Cell("fourier", "d10r6", 1.0), "fourier/d10r6/b1"),
    (Cell("legendre", "d3r40", 0.01, 0.1), "legendre/d3r40/b0.01/eps0.1"),
])
def test_cell_names(cell, name):
    assert cell.name == name


def test_run_dir_is_study_rooted(data_root):
    job = Study("spirals_capacity").jobs()[0]
    assert job.run_dir == data_root / "outputs/spirals_capacity/legendre/d4r3/b0/s1"
    assert job.wandb() == {"group": "spirals_capacity/legendre/d4r3/b0", "name": "s1",
                           "job_type": "train"}


@pytest.mark.parametrize("study, want", [
    # main at 9675a3d5, before the gauge keys existed: one study per family
    ("mnist_nat", "642c46fcfbeb38b2"),
    ("mnist12_nat", "10d8a10a77899095"),
    ("ecg200_nat", "8655b21e746a914b"),
    ("spirals_capacity", "6e96d9cb45bffc51"),
    ("jem_chlorineconcentration_nat", "e5aa0aa10afa6f80"),   # at f2035fd2, the last change of a JEM default
    # a free gauge study (uniform classes, defects every 10): re-hashed by D212 itself
    ("gauge_mnist_adam_r160", "22757eeebfb8ca93"),
])
def test_config_hash_of_a_free_run_is_stable(study, want):
    """A run that never sets a key added later keeps its hash, so its stored results are
    reused: the keys of HASH_NEUTRAL_DEFAULTS at their defaults leave it alone (D212).
    The first job of each study, without selected hyperparameters."""
    job = Study(study).jobs()[0]
    assert job.config_hash(job.compose(hparams={}), None) == want


@pytest.mark.parametrize("key, value", [
    ("born.init_kwargs.trim_bonds", True),
    ("born.init_kwargs.uniform_classes", True),
    ("trainer.gauge.kind", "scalar"),
    ("trainer.gauge.defects_every", 10),
    ("trainer.riemannian", "centre"),
])
def test_config_hash_sees_a_neutral_key_away_from_its_default(key, value):
    """A key of HASH_NEUTRAL_DEFAULTS set to anything but its default enters the hash."""
    job = Study("mnist_nat").jobs()[0]
    cfg = job.compose(hparams={})
    base = job.config_hash(cfg, None)
    OmegaConf.update(cfg, key, value)
    assert job.config_hash(cfg, None) != base


def test_hash_neutral_defaults_are_the_schema_defaults_they_were_added_with():
    """Each entry names a key that exists (a typo would neutralise nothing) at its schema
    default. Should a default ever move, its entry keeps the old value and this test
    changes with that decision."""
    cfg = Study("mnist_nat").jobs()[0].compose(hparams={})
    for key, default in runs.HASH_NEUTRAL_DEFAULTS.items():
        value = OmegaConf.select(cfg, key, throw_on_missing=True)
        if isinstance(value, DictConfig):
            value = OmegaConf.to_container(value)
        assert value == default and type(value) is type(default), key


# ── grids ───────────────────────────────────────────────────────────────────

def test_defaults_fill_the_grid():
    study = Study("mnist12_nat")
    assert study.seeds() == [1, 2, 3, 4, 5]                      # D29
    assert sorted({c.beta for c in study.cells()}) == [0, 0.01, 0.1, 0.25, 0.5, 0.9, 1]  # D86, D108
    assert all(c.eps is None for c in study.cells())             # NAT has no radius
    assert [c.beta for c in Study("spirals_nat").cells()] == [0, 0.01, 0.1, 0.25, 0.5, 0.9, 1]


def test_at_cells_carry_the_radius():
    cells = Study("spirals_at").cells()
    assert [(c.beta, c.eps) for c in cells] == [(0.0, 0.1), (0.25, 0.1), (0.5, 0.1)]  # D113


def test_embedding_settings_apply_per_cell():
    study = Study("spirals_embedding")
    hermite = next(c for c in study.cells() if c.embedding == "hermite")
    legendre = next(c for c in study.cells() if c.embedding == "legendre")
    assert Job(study, hermite, 1).compose(hparams={}).born.init_kwargs.init_method == "canonical"
    assert Job(study, legendre, 1).compose(hparams={}).born.init_kwargs.init_method == "randn_eye"


def test_cell_sets_the_model_and_beta():
    study = Study("mnist12_at")
    cfg = Job(study, Cell("legendre", "d3r20", 0.01, 0.1), 2).compose(hparams={})
    assert (cfg.born.init_kwargs.in_dim, cfg.born.init_kwargs.bond_dim) == (3, 20)
    assert cfg.trainer.beta == 0.01
    assert list(cfg.trainer.evasion.eps_rel) == [0.1]
    assert cfg.tracking.seed == 2
    assert cfg.dataset.name == "mnist_full_r12"


def test_at_must_be_warm(tmp_path, monkeypatch):
    (tmp_path / "studies").mkdir()
    (tmp_path / "studies" / "bad.yaml").write_text("dataset: spirals\nregime: at\ngrid: {arch: [d4r3]}\n")
    (tmp_path / "defaults.yaml").write_text((runs.CONFIGS / "defaults.yaml").read_text())
    monkeypatch.setattr(runs, "CONFIGS", tmp_path)
    with pytest.raises(ValueError, match="always warm"):
        Study("bad")


# ── hparams (D21, D34, D134) ──────────────────────────────────────────────────────

def test_missing_hparams_fail_loudly(tmp_path, monkeypatch):
    monkeypatch.setenv("BM4TC_DATA_ROOT", str(tmp_path))
    study = Study("spirals_at")
    with pytest.raises(LookupError, match="select spirals_at"):
        study.jobs()[0].compose()


def test_hparams_are_read_per_cell(tmp_path, monkeypatch):
    monkeypatch.setenv("BM4TC_DATA_ROOT", str(tmp_path))
    study = Study("spirals_at")
    cell = study.cells()[1]
    assert study.hparams_path == tmp_path / "outputs/spirals_at/hparams.yaml"   # D134
    study.hparams_path.parent.mkdir(parents=True)
    study.hparams_path.write_text(  # as `select spirals_at` writes it
        f"{cell.name}:\n  trainer.optimizer.kwargs.lr: 3.0e-3\n"
        "  trainer.clean_weight: 0.4\n  extra: 1\n")
    # only the study's search space is read: the lr (a stale clean_weight from
    # before D91 is ignored)
    assert study.hparams(cell) == {"trainer.optimizer.kwargs.lr": 3e-3}
    cfg = Job(study, cell, 1).compose()
    assert cfg.trainer.optimizer.kwargs.lr == 3e-3 and "clean_weight" not in cfg.trainer


def test_hparams_from_inherits_the_matching_cell(tmp_path, monkeypatch):
    monkeypatch.setenv("BM4TC_DATA_ROOT", str(tmp_path))
    study = Study("jem_chlorineconcentration_at")
    cell = next(c for c in study.cells() if c.beta == 0.25 and c.arch == "d3r10")
    for name in ("jem_chlorineconcentration_nat", "jem_chlorineconcentration_at"):
        (tmp_path / "outputs" / name).mkdir(parents=True)
    (tmp_path / "outputs/jem_chlorineconcentration_nat/hparams.yaml").write_text(
        "raw/d3r10/b0.25:\n  trainer.optimizer.kwargs.lr: 1.0e-4\n  jem.energy_l2: 3.0e-3\n"
        "  jem.sampler.step_size: 0.02\n  jem.sampler.noise_std: 0.003\n"
        "  jem.sampler.num_steps: 40\n")
    (tmp_path / "outputs/jem_chlorineconcentration_at/hparams.yaml").write_text(
        f"{cell.name}:\n  trainer.optimizer.kwargs.lr: 3.0e-4\n")
    cfg = Job(study, cell, 1).compose()
    assert (cfg.jem.sampler.step_size, cfg.jem.sampler.noise_std, cfg.jem.sampler.num_steps) \
        == (0.02, 0.003, 40)
    assert cfg.trainer.optimizer.kwargs.lr == 3e-4      # its own, not NAT's
    assert cfg.jem.energy_l2 == 3e-3                    # NAT's, relative to L_gen
    assert cfg.model == "jem" and cfg.jem.model.match_bond_dim == 10


def test_jem_study_needs_the_raw_embedding(tmp_path, monkeypatch):
    (tmp_path / "studies").mkdir()
    (tmp_path / "defaults.yaml").write_text((runs.CONFIGS / "defaults.yaml").read_text())
    (tmp_path / "studies" / "x.yaml").write_text("dataset: mnist12\nmodel: jem\nregime: nat\n"
                                                 "grid: {arch: [d3r20]}\n")
    monkeypatch.setattr(runs, "CONFIGS", tmp_path)
    with pytest.raises(ValueError, match="raw"):
        Study("x")


def test_study_without_hpo_needs_no_hparams():
    assert Study("tests/seam_nat").hparams(Cell("legendre", "d4r3", 0.0)) == {}


# ── run.json, skip / refuse / archive ───────────────────────────────────────

def _finish(job, config_hash="h1"):
    assert job.claim(config_hash)
    (job.run_dir / "models").mkdir()
    (job.run_dir / "models" / "model").write_text("checkpoint")
    job.write_manifest(job.compose(), None, config_hash, "2026-10-06T00:00:00", {"objective": 1.0})


def test_unfinished_run_is_restarted():
    job = Study("tests/seam_nat").jobs()[0]
    job.run_dir.mkdir(parents=True)
    (job.run_dir / "partial").write_text("x")
    assert job.claim("h1")
    assert not (job.run_dir / "partial").exists()


def test_finished_run_with_same_config_is_skipped():
    job = Study("tests/seam_nat").jobs()[0]
    _finish(job)
    assert job.claim("h1") is False
    assert (job.run_dir / "run.json").exists()


def test_finished_run_with_other_config_is_never_overwritten():
    job = Study("tests/seam_nat").jobs()[0]
    _finish(job)
    with pytest.raises(RunConflict, match="--replace"):
        job.claim("h2")
    assert json.loads((job.run_dir / "run.json").read_text())["config_hash"] == "h1"


def test_replace_archives_the_old_run(data_root):
    job = Study("tests/seam_nat").jobs()[0]
    _finish(job)
    assert job.claim("h2", replace=True)
    archived = list((data_root / "outputs/tests/seam_nat/.replaced").rglob("run.json"))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text())["config_hash"] == "h1"
    assert not (job.run_dir / "run.json").exists()


def test_config_hash_follows_config_and_warm_start():
    job = Study("tests/seam_nat").jobs()[0]
    cfg = job.compose()
    h = job.config_hash(cfg, None)
    assert job.config_hash(cfg, None) == h
    assert job.config_hash(cfg, {"run": "x", "hash": "abc"}) != h
    cfg.trainer.max_epoch += 1
    assert job.config_hash(cfg, None) != h
    cfg.trainer.max_epoch -= 1
    cfg.tracking.mode = "online"  # W&B settings do not make a different run
    assert job.config_hash(cfg, None) == h


# ── warm starts (D19) ───────────────────────────────────────────────────────

def test_warm_start_finds_the_nat_run_by_manifest():
    nat = Study("tests/seam_nat").jobs()[0]
    at = Study("tests/seam_at").jobs()[0]
    with pytest.raises(LookupError, match="train tests/seam_nat first"):
        at.warm_source()
    _finish(nat)
    assert at.warm_source() == {"run": str(nat.run_dir), "hash": "h1"}
    assert [d for d, _ in find_runs(regime="nat", seed=42)] == [nat.run_dir]


def test_archived_runs_are_not_found():
    nat = Study("tests/seam_nat").jobs()[0]
    _finish(nat)
    nat.claim("h2", replace=True)
    assert find_runs(study="tests/seam_nat") == []


# ── prune (D22) ─────────────────────────────────────────────────────────────

def _finished_study(name, seeds):
    from bm4tc.pipeline import stages  # noqa: F401  (imports torch; only here)
    study = Study(name)
    study.cfg.seeds = seeds
    for job in study.jobs():
        _finish(job)
    return study


def test_prune_keeps_results_and_one_seed_per_cell(data_root):
    from bm4tc.pipeline import stages
    study = _finished_study("tests/seam_nat", [1, 2, 3])
    plan = stages.prune_plan(study, "keep-one")
    assert [p.parent.name for p in plan] == ["s2", "s3"]
    stages.prune(study, "keep-one", yes=True)
    s1, s2, _ = study.jobs()
    assert s1.checkpoint.exists() and not s1.pruned
    assert s2.pruned and (s2.run_dir / "run.json").exists()
    assert stages.prune_plan(study, "all") == [s1.run_dir / "models"]


def test_pruned_run_is_skipped_unless_replaced(data_root):
    from bm4tc.pipeline import stages
    study = _finished_study("tests/seam_nat", [42])
    stages.prune(study, "all", yes=True)
    job = study.jobs()[0]
    assert job.claim("h1") is False                               # results are kept
    with pytest.raises(LookupError, match="was pruned"):
        Study("tests/seam_at").jobs()[0].warm_source()
    assert job.claim("h1", replace=True)                          # retrain it
    assert len(list((data_root / "outputs/tests/seam_nat/.replaced").rglob("run.json"))) == 1


def test_prune_old_deletes_the_archive(data_root):
    from bm4tc.pipeline import stages
    study = _finished_study("tests/seam_nat", [42])
    study.jobs()[0].claim("h2", replace=True)
    assert stages.prune_plan(study, "old") == [data_root / "outputs/tests/seam_nat/.replaced"]
    stages.prune(study, "old", yes=True)
    assert stages.prune_plan(study, "old") == []


def test_arch_settings_apply_to_their_arch_only(tmp_path, monkeypatch):
    """``archs:`` sets run config per arch, over the study's ``config`` (D79)."""
    configs = tmp_path / "configs"   # compose() needs the whole config tree
    shutil.copytree(runs.CONFIGS, configs)
    (configs / "studies" / "x.yaml").write_text(
        "dataset: mnist\nregime: nat\ngrid: {arch: [d3r10, d3r40, d3r80], beta: [0]}\n"
        "archs:\n  d3r40: {trainer.micro_batch_size: 256}\n"
        "  d3r80: {trainer.micro_batch_size: 128}\n")
    monkeypatch.setattr(runs, "CONFIGS", configs)
    study = Study("x")
    micro = {c.arch: Job(study, c, 1).compose(hparams={}).trainer.micro_batch_size
             for c in study.cells()}
    assert micro == {"d3r10": None, "d3r40": 256, "d3r80": 128}


def test_detector_masks_enter_adaptive_det_hash_only_when_set(monkeypatch):
    """D193: an empty ``detector_masks`` leaves the hash as before the key existed, so
    stored detector results stay valid; masks change ``adaptive_det``'s hash only."""
    from omegaconf import OmegaConf
    from bm4tc.pipeline import analyse as A
    analysis = OmegaConf.load("configs/defaults.yaml").analysis
    assert list(analysis.detector_masks) == []
    budgets, run = [0.1], "abc"
    empty = {p: A.part_hash(p, analysis, budgets, run) for p in ("adaptive", "adaptive_det")}

    before = OmegaConf.create(OmegaConf.to_container(analysis))
    del before["detector_masks"]
    with monkeypatch.context() as m:
        m.setitem(A.SETTINGS, "adaptive_det", ("attack", "batch_size", "adaptive"))
        assert A.part_hash("adaptive_det", before, budgets, run) == empty["adaptive_det"]

    masked = OmegaConf.merge(analysis, {"detector_masks": [{"window": 0.67}]})
    assert A.part_hash("adaptive_det", masked, budgets, run) != empty["adaptive_det"]
    assert A.part_hash("adaptive", masked, budgets, run) == empty["adaptive"]
