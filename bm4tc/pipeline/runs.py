"""Studies, jobs and runs: the one owner of run names, run directories and run.json.

A study (``configs/studies/<name>.yaml``, merged onto ``configs/defaults.yaml``)
is a grid of cells (embedding x arch x beta [x eps for AT]) times seeds. Each
(cell, seed) is a :class:`Job`; :meth:`Job.compose` builds its run config with the
Hydra compose API on the schema (D25).

Names follow D14: identity axes only, as prefix + value (``d3r40``, ``a0.01``,
``eps0.1``, ``s3``). A run lives at::

    {data root}/outputs/{study}/{embedding}/{arch}/b{beta}[/eps{eps}]/s{seed}/

and is finished when it holds ``run.json`` (D17): identity, warm-start source,
git sha, launch time, the resolved config and its hash. Nothing parses run paths;
runs are found by reading manifests.

A cell's HPO lives next to its seed runs, in ``{cell}/hpo/``: one Optuna study
(``journal.log``) and one directory per trial (``t{n}/``, curves only, no
checkpoint; D22). Trials train with the study's first seed (:meth:`Study.hpo_job`).
"""

import dataclasses
import datetime
import hashlib
import itertools
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydra import compose, initialize_config_dir
from omegaconf import MISSING, DictConfig, OmegaConf, open_dict

from bm4tc.pipeline.config import register
from bm4tc.pipeline.paths import data_root

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
REGIMES = ("nat", "at")
MODELS = ("mps", "jem")
RAW = "raw"                            # the embedding axis of a JEM study: none

# Config keys added after studies were stored, each with the default it was added with
# (D212). Job.config_hash leaves a key out while it holds that value, so a run that never
# set it keeps the hash it was stored under and its results are reused. Every later key
# with a default goes here, at the value it is added with (not whatever its default
# becomes later). A dotted key may name a whole section, compared as a whole.
HASH_NEUTRAL_DEFAULTS: Dict[str, Any] = {
    "born.init_kwargs.trim_bonds": False,                  # D192
    "born.init_kwargs.uniform_classes": False,             # D196
    "trainer.gauge": {"kind": "none", "every": 1, "rate": None, "defects_every": 1},  # D190
    "trainer.riemannian": False,                           # D192, D210
}

# The ``jem`` node of every MPS run stored so far. An MPS run does not read that node, so it
# is hashed as if it still held these values, and a change to the JEM leaves MPS results alone.
MPS_JEM_NODE: Dict[str, Any] = {
    "energy_l2": 1e-4, "grad_clip": 10.0, "input_noise_std": 0.01,
    "model": {"activation": "silu", "depth": 2, "hidden_dims": None,
              "input_range": [-1.0, 1.0], "match_bond_dim": 20, "match_in_dim": 3},
    "sampler": {"buffer_size": 10000, "noise_std": 0.005, "num_steps": 20,
                "reinit_probability": 0.05, "step_size": 0.01, "track_diagnostics": False},
    "valid_sampler": {"batch_size": 256, "buffer_size": 2048, "noise_std": 0.005,
                      "num_batches": 4, "num_steps": 100, "reinit_probability": 0.1,
                      "seed": 12345, "step_size": 0.05},
}

register()


def outputs_root() -> Path:
    return data_root() / "outputs"


# ── Study schema ────────────────────────────────────────────────────────────

@dataclass
class GridConfig:
    embedding: List[str] = MISSING
    arch: List[str] = MISSING          # d{in_dim}r{bond_dim}, e.g. d3r40
    beta: List[float] = MISSING        # weight of the generative term per variable (D86)
    eps: List[float] = MISSING         # AT training radius (eps_rel); NAT ignores it


@dataclass
class PruningConfig:
    """Median pruning of HPO trials (D81)."""
    enabled: bool = MISSING
    warmup: float = MISSING          # no pruning before this fraction of trainer.max_epoch
    startup_trials: int = MISSING    # finished trials before the pruner acts


@dataclass
class HPOConfig:
    trials_per_param: int = MISSING  # n_trials = trials_per_param x tuned hparams (D81)
    space: Dict[str, Any] = field(default_factory=dict)
    pruning: PruningConfig = field(default_factory=PruningConfig)


@dataclass
class HparamsFromConfig:
    """Selected hparams taken from another study's matching cell (same embedding,
    arch, beta): e.g. JEM-AT's SGLD settings from the JEM NAT study."""
    study: str = MISSING
    params: List[str] = MISSING


@dataclass
class GibbsConfig:
    num_bins: int = MISSING
    batch_size: int = MISSING


@dataclass
class SGLDPurifyConfig:
    steps: int = MISSING
    step_size: float = MISSING
    noise_std: float = MISSING
    batch_size: int = MISSING


@dataclass
class SweepPurifyConfig:
    """Sweep purification: Gibbs for the MPS, SGLD for JEM (D72)."""
    enabled: bool = MISSING
    sweeps: List[int] = MISSING
    step: Optional[float] = MISSING      # per-sweep window; None = the whole input range (D132)
    subsample: Optional[int] = MISSING
    adaptive_seeds: Optional[List[int]] = MISSING  # runs whose analysis attacks it adaptively (D132)
    adaptive_restarts: Optional[int] = MISSING     # its attack's restarts; None = attack.restarts (D135)
    gibbs: GibbsConfig = field(default_factory=GibbsConfig)
    sgld: SGLDPurifyConfig = field(default_factory=SGLDPurifyConfig)


@dataclass
class AttackConfig:
    """PGD on the bare classifier (``rob``, the examples of every transfer number) and
    the adaptive attacks' steps and restarts: one attack strength (D149)."""
    steps: int = MISSING
    restarts: int = MISSING
    subsample: Optional[int] = MISSING   # test points attacked (fixed, seed 0; D117); None = all


@dataclass
class AdaptiveConfig:
    """Adaptive attacks through purifier and detector (D96)."""
    enabled: bool = MISSING
    percentile: float = MISSING  # the detector's one threshold attacked (D122)
    eot: int = MISSING          # draws per step for a random purifier (Gibbs, SGLD)
    eval_draws: int = MISSING   # fresh draws scoring a random purifier's examples
    seeds: Optional[List[int]] = MISSING # the seed runs it analyses (D129); None = every one


@dataclass
class AnalysisConfig:
    """What `analyse` computes per run; values in configs/defaults.yaml (D20)."""
    attack: AttackConfig = field(default_factory=AttackConfig)
    joint_attack: bool = MISSING
    rob_ceiling: bool = MISSING
    rob_ceiling_cells: int = MISSING
    percentiles: List[float] = MISSING
    purify_delta: List[float] = MISSING
    purify_steps: int = MISSING
    batch_size: int = MISSING
    sweep_purify: SweepPurifyConfig = field(default_factory=SweepPurifyConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    # the detector's attack also confined to each image mask, a one-key mapping
    # ({window: s}, {data: f}, {digit: k}; bm4tc.analysis.adaptive.image_masks, D193)
    detector_masks: List[Dict[str, Any]] = MISSING


@dataclass
class StudyConfig:
    dataset: str = MISSING             # an option of configs/dataset/
    regime: str = MISSING              # nat | at
    model: str = "mps"                 # mps | jem (JEM: embedding axis [raw], D70)
    init: str = "cold"                 # cold | warm; AT is always warm (D19)
    warm_from: Optional[str] = None    # the study holding the beta=0 NAT runs; default [jem_]{dataset}_nat
    seeds: Any = MISSING               # n (seeds 1..n) or a list of seeds
    grid: GridConfig = field(default_factory=GridConfig)
    embeddings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)   # fixed run-config values
    archs: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # per-arch run config, over `config`
    hpo: Optional[HPOConfig] = None    # None: no HPO, the study fixes every hparam
    hparams_from: Optional[HparamsFromConfig] = None
    budgets: List[float] = MISSING
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)


# ── Names ───────────────────────────────────────────────────────────────────

_ARCH = re.compile(r"d(\d+)r(\d+)")


def parse_arch(arch: str) -> tuple[int, int]:
    """``d3r40`` -> (in_dim 3, bond_dim 40)."""
    m = _ARCH.fullmatch(arch)
    if m is None:
        raise ValueError(f"arch {arch!r} is not d<in_dim>r<bond_dim>")
    return int(m.group(1)), int(m.group(2))


@dataclass(frozen=True)
class Cell:
    embedding: str
    arch: str
    beta: float
    eps: Optional[float] = None        # AT only

    @property
    def name(self) -> str:
        """``legendre/d3r40/b0.5[/eps0.1]``: the cell's path below its study."""
        name = f"{self.embedding}/{self.arch}/b{self.beta:g}"
        return name if self.eps is None else f"{name}/eps{self.eps:g}"

    def values(self, model: str = "mps") -> Dict[str, Any]:
        """The run-config values this cell fixes. For JEM the arch is the MPS it
        is sized to (D70)."""
        in_dim, bond_dim = parse_arch(self.arch)
        if model == "jem":
            values = {"jem.model.match_in_dim": in_dim, "jem.model.match_bond_dim": bond_dim}
        else:
            values = {"born.embedding": self.embedding, "born.init_kwargs.in_dim": in_dim,
                      "born.init_kwargs.bond_dim": bond_dim}
        values["model"] = model
        values["trainer.beta"] = self.beta
        if self.eps is not None:
            values["trainer.evasion.eps_rel"] = [self.eps]
        return values


# ── Studies and jobs ────────────────────────────────────────────────────────

class Study:
    """A study file merged onto ``configs/defaults.yaml``; unknown keys fail."""

    def __init__(self, name: str):
        self.name = name
        path = CONFIGS / "studies" / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No study {name!r} at {path}")
        self.cfg: StudyConfig = OmegaConf.merge(
            OmegaConf.structured(StudyConfig),
            OmegaConf.load(CONFIGS / "defaults.yaml"),
            OmegaConf.load(path),
        )
        if self.cfg.model not in MODELS:
            raise ValueError(f"{name}: model must be one of {MODELS}, got {self.cfg.model!r}")
        if (self.cfg.model == "jem") != (list(self.cfg.grid.embedding) == [RAW]):
            raise ValueError(f"{name}: a JEM study, and only a JEM study, has grid.embedding "
                             f"[{RAW}] (got {list(self.cfg.grid.embedding)})")
        if self.cfg.regime not in REGIMES:
            raise ValueError(f"{name}: regime must be one of {REGIMES}, got {self.cfg.regime!r}")
        if self.cfg.init not in ("cold", "warm"):
            raise ValueError(f"{name}: init must be cold or warm, got {self.cfg.init!r}")
        if self.cfg.regime == "at" and self.cfg.init != "warm":
            raise ValueError(f"{name}: AT runs are always warm (D19); set init: warm")
        if self.cfg.regime == "at" and not set(self.cfg.grid.eps) <= set(self.cfg.budgets):
            raise ValueError(f"{name}: training radii {list(self.cfg.grid.eps)} must be in "
                             f"budgets {list(self.cfg.budgets)}: one radius grid (D3)")

    @property
    def regime(self) -> str:
        return self.cfg.regime

    @property
    def warm(self) -> bool:
        return self.cfg.init == "warm"

    @property
    def warm_from(self) -> str:
        prefix = "jem_" if self.cfg.model == "jem" else ""
        return self.cfg.warm_from or f"{prefix}{self.cfg.dataset}_nat"

    def seeds(self) -> List[int]:
        seeds = self.cfg.seeds
        return list(range(1, seeds + 1)) if isinstance(seeds, int) else list(seeds)

    def cells(self) -> List[Cell]:
        g = self.cfg.grid
        eps = list(g.eps) if self.regime == "at" else [None]
        return [Cell(e, a, float(b), None if ep is None else float(ep))
                for e, a, b, ep in itertools.product(g.embedding, g.arch, g.beta, eps)]

    def jobs(self) -> List["Job"]:
        return [Job(self, cell, seed) for cell in self.cells() for seed in self.seeds()]

    # ── HPO (D21, D22, D34) ─────────────────────────────────────────────────

    def hpo_job(self, cell: Cell) -> "Job":
        """The job whose config and warm start every HPO trial of the cell uses."""
        return Job(self, cell, self.seeds()[0])

    @property
    def n_trials(self) -> int:
        """Trials per cell: ``trials_per_param`` for each tuned hparam (D81)."""
        return self.cfg.hpo.trials_per_param * len(self.cfg.hpo.space)

    def hpo_dir(self, cell: Cell) -> Path:
        return outputs_root() / self.name / cell.name / "hpo"

    @property
    def hparams_path(self) -> Path:
        """Written by ``select`` only (D34); study data beside ``results.csv``, so it
        outlives the checkout that selected it (D134)."""
        return outputs_root() / self.name / "hparams.yaml"

    def hparams(self, cell: Cell) -> Dict[str, Any]:
        """The selected hparams of a cell (D21, D34); every key of the HPO space."""
        if self.cfg.hpo is None:
            return {}
        wanted = set(self.cfg.hpo.space)
        path = self.hparams_path
        selected = OmegaConf.to_container(OmegaConf.load(path)) if path.exists() else {}
        got = selected.get(cell.name, {})
        missing = wanted - set(got)
        if missing:
            raise LookupError(
                f"{self.name}: no selected hparams for cell {cell.name} "
                f"(missing {sorted(missing)} in {self.hparams_path}); "
                f"run HPO and `select {self.name}` first"
            )
        return {k: got[k] for k in sorted(wanted)}


    def inherited(self, cell: Cell) -> Dict[str, Any]:
        """The hparams ``hparams_from`` names, as selected for the matching cell of
        that study; they apply before this study's own hparams."""
        source = self.cfg.hparams_from
        if source is None:
            return {}
        other = Study(source.study)
        selected = other.hparams(Cell(cell.embedding, cell.arch, cell.beta))
        missing = set(source.params) - set(selected)
        if missing:
            raise LookupError(f"{self.name}: hparams_from {source.study} has no "
                              f"{sorted(missing)} (not in its HPO space)")
        return {k: selected[k] for k in source.params}


class RunConflict(RuntimeError):
    """A finished run with a different config sits where a job would write."""


@dataclass(frozen=True)
class Job:
    study: Study
    cell: Cell
    seed: int

    @property
    def run_dir(self) -> Path:
        return outputs_root() / self.study.name / self.cell.name / f"s{self.seed}"

    @property
    def name(self) -> str:
        return f"{self.study.name}/{self.cell.name}/s{self.seed}"

    def identity(self) -> Dict[str, Any]:
        c = self.cell
        return {"study": self.study.name, "dataset": self.study.cfg.dataset,
                "model": self.study.cfg.model, "regime": self.study.regime,
                "embedding": c.embedding, "arch": c.arch,
                "beta": c.beta, "eps": c.eps, "seed": self.seed}

    def wandb(self, trial: Optional[int] = None) -> Dict[str, str]:
        """W&B grouping (D47): one group per grid cell, its seeds (or HPO trials)
        as runs."""
        group = f"{self.study.name}/{self.cell.name}"
        if trial is not None:
            return {"group": group, "name": f"t{trial}", "job_type": "hpo"}
        return {"group": group, "name": f"s{self.seed}", "job_type": "train"}

    def values(self, hparams: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Every run-config value this job sets, in order of precedence (later wins).
        ``hparams``: the cell's selected ones if None, else these (an HPO trial)."""
        if hparams is None:
            hparams = self.study.hparams(self.cell)
        values = {
            **self.cell.values(self.study.cfg.model),
            **self.study.cfg.embeddings.get(self.cell.embedding, {}),
            **self.study.cfg.config,
            **self.study.cfg.archs.get(self.cell.arch, {}),
            **self.study.inherited(self.cell),
            **hparams,
            "tracking.seed": self.seed,
        }
        return OmegaConf.to_container(OmegaConf.create(values), resolve=True)

    def compose(self, hparams: Optional[Dict[str, Any]] = None) -> DictConfig:
        """The run config: config.yaml with the study's dataset and regime, then
        this job's values set key by key on the schema (an unknown key fails).
        ``hparams`` as in :meth:`values`."""
        with initialize_config_dir(str(CONFIGS), version_base=None):
            cfg = compose("config", overrides=[
                f"dataset={self.study.cfg.dataset}", f"trainer={self.study.regime}",
            ])
        for key, value in self.values(hparams).items():
            # The parent must exist and not be None: setting a key below NAT's
            # `evasion: null` would otherwise create an attack. Below a typed node
            # the schema (struct mode) rejects unknown keys; open dicts such as
            # optimizer.kwargs take new ones.
            parent = key.rpartition(".")[0]
            node = OmegaConf.select(cfg, parent, default=None) if parent else cfg
            if not isinstance(node, DictConfig):
                raise KeyError(f"{self.study.name}: {key!r}: no config node {parent!r} "
                               f"in a {self.study.regime} run")
            if dataclasses.is_dataclass(OmegaConf.get_type(node)):
                OmegaConf.update(cfg, key, value, merge=False)
            else:
                with open_dict(node):
                    OmegaConf.update(cfg, key, value, merge=False)
        return cfg

    # ── Warm start (D19) ────────────────────────────────────────────────────

    def warm_source(self) -> Optional[Dict[str, str]]:
        """The finished beta=0 NAT run of the same dataset/embedding/arch/seed in
        the study's ``warm_from`` study, as ``{"run": dir, "hash": config hash}``;
        None for a cold job."""
        if not self.study.warm:
            return None
        want = {"study": self.study.warm_from, "dataset": self.study.cfg.dataset,
                "model": self.study.cfg.model, "regime": "nat", "embedding": self.cell.embedding,
                "arch": self.cell.arch, "beta": 0.0, "seed": self.seed}
        found = find_runs(**want)
        if len(found) != 1:
            raise LookupError(
                f"{self.name}: warm start needs exactly one finished run matching "
                f"{want}, found {len(found)}" + (f": {[str(d) for d, _ in found]}" if found else "")
                + f"; train {self.study.warm_from} first"
            )
        run_dir, manifest = found[0]
        if not (run_dir / "models" / "model").exists():
            raise LookupError(
                f"{self.name}: the warm-start run {run_dir} was pruned; retrain it with "
                f"`train {self.study.warm_from} --cell {self.cell.embedding}/{self.cell.arch}/a0 "
                f"--seed {self.seed} --replace`")
        return {"run": str(run_dir), "hash": manifest["config_hash"]}

    # ── run.json (D17) ──────────────────────────────────────────────────────

    def config_hash(self, cfg: DictConfig, init: Optional[Dict[str, str]]) -> str:
        """What makes two runs the same run: the resolved config (W&B settings
        aside) and the warm start it continues from. A key of HASH_NEUTRAL_DEFAULTS
        at its default is left out, and an MPS run's unused JEM node is MPS_JEM_NODE."""
        content = OmegaConf.to_container(cfg, resolve=True)
        content.pop("tracking")
        if content["model"] == "mps":
            content["jem"] = MPS_JEM_NODE
        for key, default in HASH_NEUTRAL_DEFAULTS.items():
            *path, leaf = key.split(".")
            section = content
            for part in path:
                section = section.get(part) if isinstance(section, dict) else None
            # json, not ==: false and 0 differ, as they do in the hash
            if (isinstance(section, dict) and leaf in section
                    and json.dumps(section[leaf], sort_keys=True) == json.dumps(default, sort_keys=True)):
                del section[leaf]
        content["seed"] = self.seed
        content["init"] = init and init["hash"]
        blob = json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "models" / "model"

    @property
    def pruned(self) -> bool:
        """Finished, but ``prune`` removed the checkpoint (results are kept)."""
        return (self.run_dir / "run.json").exists() and not self.checkpoint.exists()

    def claim(self, config_hash: str, replace: bool = False) -> bool:
        """Make the run dir ready for this job; False if it is already done.

        - finished with the same config hash: done, skip (a relaunch resumes);
          if ``prune`` removed its checkpoint, ``replace`` retrains it;
        - finished with another hash: raise :class:`RunConflict`, unless
          ``replace``, which first moves the old run to
          ``outputs/{study}/.replaced/{date}/...`` (deleted only by ``prune``);
        - started but unfinished (no run.json): cleared and restarted.
        """
        run_dir = self.run_dir
        manifest = run_dir / "run.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())["config_hash"]
            if old == config_hash and not (replace and self.pruned):
                if self.pruned:
                    logger.info(f"{self.name}: finished, checkpoint pruned; "
                                "--replace retrains it")
                return False
            if not replace:
                raise RunConflict(
                    f"{run_dir} holds a finished run with config {old}; this job's is "
                    f"{config_hash} (the study, its hparams, the defaults or the warm "
                    f"start changed). Pass --replace to move the old run to "
                    f"{outputs_root() / self.study.name / '.replaced'}/."
                )
            archive(self.study.name, run_dir)
        elif run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        return True

    def write_manifest(self, cfg: DictConfig, init: Optional[Dict[str, str]],
                       config_hash: str, launched: str, result: Dict[str, Any]) -> None:
        """Mark the run finished: written last, after the checkpoint."""
        manifest = {
            "identity": self.identity(),
            "cell": self.cell.name,
            "init": init,
            "git": _git_version(),
            "launched": launched,
            "finished": datetime.datetime.now().isoformat(timespec="seconds"),
            "config_hash": config_hash,
            "result": result,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }
        (self.run_dir / "run.json").write_text(json.dumps(manifest, indent=2, default=str))


def archive(study: str, path: Path) -> Path:
    """Move a run or HPO dir of a study to ``outputs/{study}/.replaced/{date}/``,
    keeping its path below the study; only ``prune`` deletes it from there."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = outputs_root() / study
    dest = root / ".replaced" / stamp / path.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    return dest


def find_runs(**identity) -> List[tuple[Path, Dict[str, Any]]]:
    """Finished runs whose run.json identity matches every given axis (D17).
    ``study`` narrows the search to that study's directory."""
    root = outputs_root()
    if "study" in identity:
        root = root / identity["study"]
    found = []
    for manifest in sorted(root.rglob("run.json")) if root.exists() else []:
        if ".replaced" in manifest.parts:
            continue
        data = json.loads(manifest.read_text())
        if all(data["identity"].get(k) == v for k, v in identity.items()):
            found.append((manifest.parent, data))
    return found


def _git_version() -> str:
    """HEAD's sha, with ``+dirty`` when the working tree has uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO, capture_output=True, text=True, check=True).stdout
        return sha + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
