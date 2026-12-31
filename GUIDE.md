# Guide

How bm4tc works: the model and the objective, the vocabulary, the pipeline from a
study file to a paper figure, where in the code each piece lives, and the rules for
changing it. The reasons behind the design are numbered decisions (D1, D2, ...), cited
here and in the code where they matter; the decision log and the design notes (cited
as `notes:<name>`, e.g. `notes:adaptive`) are kept with the project's notes, outside
this repository.

## 1. The model

**MPS Born machine** (`bm4tc/core/model.py`, `ConditionalBornMachine`, a
`tensorkrowch` MPS). Each input feature x_i is embedded into a d-dimensional vector
φ(x_i) (`bm4tc/core/embeddings.py`: legendre, fourier, cosine, hermite, chebychev1/2). An MPS
of rank R, with one extra site for the class, contracts the embedded input
into amplitudes ψ(x, c) (complex64 by default, D4). The Born rule gives

    p(x, c) = |ψ(x, c)|² / Z,   Z = Σ_c ∫ |ψ(x, c)|² dx   (exact, by contracting the MPS with itself)

so p(c | x), log p(x) and their gradients are all exact. Contracting the MPS with
itself gives ∫ |ψ|² only because the embedding is orthonormal, ∫ φ(x) φ(x)ᵀ dx = I
(`tests/unit/test_embeddings.py` checks every embedding; the table says on which
domain). Long chains (MNIST: 145
sites) overflow float32, so contractions run in the log domain with norm
accumulation (the only amplitude path, D89; renormalized every 8 sites for Legendre, every 4 otherwise, D119, D120), and `log Z` is computed by a zip-up contraction.
These caches belong to the model, keyed on the parameters' versions (D31, D55). This
numerical core is not touched outside a dedicated track (D30; see "Rules for changes").

| Embedding | Input range | Note |
|---|---|---|
| `legendre` (default) | [−1, 1] | orthonormal Legendre polynomials |
| `fourier` | [0, 1] | tensorkrowch's; periodic, so φ(0) = φ(1) |
| `cosine` | [0, 1] | √2 cos πkx; flat at both ends (orthonormality proved in its docstring), so attacks stay 10⁻³ of the range inside them (D178), and the attack on a detector runs in both boxes (D179) |
| `hermite` | [−4, 4] | Hermite functions, orthonormal on ℝ; `init_method: canonical` |
| `chebychev1` | [−0.99, 0.99] | orthonormal on (−1, 1); the weight diverges at ±1 |
| `chebychev2` | [−0.99, 0.99] | orthonormal on (−1, 1); φ(±1) = 0 would be unreachable |

The others are orthonormal on their input range. Hermite and Chebyshev normalise the
density on the larger domain, so it puts some mass outside the data's range.

Data are rescaled to the embedding's input range (JEM: [−1, 1], no embedding).

**Architecture names:** `d3r40` = embedding dimension d = 3, rank R = 40.

**The model interface** (`bm4tc/core/interface.py`, D69). Everything after training
sees a model only through `log_joint(x)` = log p(x, c) + C (shape B × K,
differentiable in x), `log_normalizer()` = C, `input_range`, `out_dim` and `reset()`.
`class_probabilities`, `log_px`, the PGD loss and the joint-attack loss are defined
once on top. The MPS gives C = log Z exactly; JEM gives C = 0, so its log p(x) is
unnormalised (fine for thresholds and purification, not comparable across models).

**JEM baseline** (`bm4tc/core/jem/`, D35, D70–D74). A two-hidden-layer MLP whose
logits are log p(x, c) up to a constant. Its parameter count is matched to an MPS:
a JEM study's `arch: d3r40` means "the MLP whose real parameter count is nearest to
the real degrees of freedom of the complex d3r40 MPS". It trains with the same
objective; L_gen is contrastive, with SGLD negatives from a replay buffer. Validation
estimates its log Z by annealed importance sampling (`core/jem/partition.py`). Its own
defence is SGLD purification, the counterpart of the MPS's Gibbs purification.

## 2. Training

One objective for both regimes and both models (`bm4tc/core/objective.py`,
`bm4tc/core/train.py`, D15, D18, D71, D86):

    L = (1 − β) · L_dis(x_adv) + (β / N) · L_gen(x)

N = n + 1 counts the modelled variables (the n features and the class), so L_gen / N
is the generative loss per variable and L is a weighted mean of per-variable NLLs:
every loss is in **nats per variable** (D86). In training, p(x) is the density on the
model's input range; the analysis reports log-densities on the unit interval, ln(hi − lo)
per feature apart, so they compare across embeddings and models (D170,
`bm4tc/pipeline/metrics.py`).

- **NAT** (natural training): no attack, so L = (1 − β) · L_dis(x) + (β / N) · L_gen(x)
  = (1 − s) · L_dis + s · L_x with s = β·n/N and L_x = −log p(x) / n (nats per feature).
  β = 0 is a plain discriminative classifier, β = 1 a pure density model. The
  pre-D86 α (TPM) is the same objective up to a factor: β/(1−β) = N·α/(1−α).
- **AT** (adversarial training): x_adv from PGD at radius ε (`trainer.evasion`),
  plain PGD-AT (D80, D91). The generative term always sees clean data. Training
  it on adversarial points would teach p(x) to like them, which defeats detection
  and purification (D18; kept in mind as an ablation). AT runs start from the
  selected β = 0 NAT run of the same cell and seed (warm start, D19). The radius ramps
  up over the first 70% of epochs (curriculum, D40, D61).
- **Norm control** (MPS): a soft penalty strength · (log Z − target)² / N keeps log Z
  near a target, so the amplitudes stay in float range (`trainer.norm_control`;
  optional hard rescaling every k steps).
- **Gauge** (MPS, D190, `bm4tc/core/gauge.py`): a gauge change (A ← A S, B ← B S⁻ᵀ on a
  bond) leaves ψ unchanged, so it acts only through the optimiser, which (Adam) is not
  gauge-equivariant. `trainer.gauge.kind`: `none` (default), `scalar` (every core at the
  geometric-mean norm; Adam's moments move exactly) or `balanced` (towards A†A = (B†B)ᵀ,
  the minimal node norm: exact sweeps, or with `rate` one soft step), after every
  `every`-th step. The training log carries `gauge/*` diagnostics at every validation
  (also under `none`); the bond defects, which are costly at large R, only at the first and
  every `defects_every`-th one. Optimiser arms beside Adam: `sgd`, and `normalized_gd` (each core
  moves by lr along its normalised gradient).
- **Isometric form** (MPS, D192, D195, D210, `bm4tc/core/pogo.py`): `trainer.riemannian`
  other than `false` starts from the canonical form centred at the class core (QR sweeps,
  then the class core normalised: Z = 1) and keeps every core an isometry towards it with
  POGO's step after the base optimiser's. The gauge then never changes and the norm is
  held by the constraint. The value says where a training step reads log Z (evaluation
  and selection always contract it exactly): `centre`, log ‖class core‖² with no norm
  contraction (POGO as in the paper), or `contracted`, the full contraction with its
  gradient reaching every core (D192's variant). Any base optimiser runs; POGO assumes one
  linear in the gradient (`vadam`, one second moment per core, the paper's; `sgd`;
  `normalized_gd`). Under element-wise `adam` the gradient's normal part leaks into the
  step, so the two reads then step differently. It needs `born.init_kwargs.trim_bonds: true` (bonds capped at the rank their outer side
  can carry), `trainer.norm_control.soft_strength: 0` and `trainer.gauge.kind: none`; the
  Trainer raises otherwise. The training log carries `isometry/defect_max`.
- **Uniform classes at the start** (MPS, D196): `born.init_kwargs.uniform_classes: true`
  starts `randn_eye` at p(c|x) = 1/C instead of at class 0 with the others at 1e-9 (whose
  first gradient freezes the class core under `vadam`). Default off; it raises with another
  `init_method`.
- **Selection** (D8): every `eval_every` epochs the same objective is evaluated on the
  validation split (AT: on a fixed attacked subset). The epoch with the lowest
  `objective/valid` is kept. `patience` counts validations. HPO and the choice
  between trials use the same quantity. There is no other selection rule.

## 3. Vocabulary

| Term | Meaning |
|---|---|
| `nat`, `at` | the regimes above (D10) |
| β | weight of the generative term per variable (D86); α in the TPM paper |
| ε, δ, budget | attack radius ε, purification radius δ: **relative**, a fraction of the input range (legendre: [−1, 1], so ε = 0.1 is 0.2 in input units). One grid, `budgets` in `configs/defaults.yaml`, serves AT training, attacks, detection and purification (D3) |
| study | `configs/studies/<name>.yaml`: a dataset, a regime, a model, a grid, seeds, an HPO space |
| cell | one grid point: `legendre/d3r40/b0.5[/eps0.1]` |
| run | one (cell, seed): `outputs/<study>/<cell>/s<seed>/` |
| paper | `configs/papers/<name>.yaml`: figures and tables drawn from studies |

Names hold identity axes only, as prefix + value (`d3r40`, `b0.5`, `eps0.1`, `s3`).
Learning rates and other hyperparameters never appear in names (D14).

## 4. Code map

```
bm4tc/core/        the maths; no files, no configs
  model.py           ConditionalBornMachine (MPS): log|ψ|², log Z
  sampling.py        SamplingMPS: tk develop's condition and sample on 1.1.6 (D100, D101)
  embeddings.py      feature maps; budget conversion (rel_to_abs, fmt_budget)
  interface.py       the model interface for analysis (D69)
  objective.py       losses, mixed objective, norm control, optimizers, Evaluation / evaluate()
  gauge.py           gauge steps after the optimizer's (scalar, balanced) and their diagnostics (D190)
  pogo.py            the isometric form: its start, POGO's step around the base optimizer (D192)
  train.py           Trainer (MPS, NAT and AT); step and validation captured as CUDA graphs (D90, D92)
  graphs.py          Graphs / Graphed: functions replayed from CUDA graphs (one pool each)
  attacks.py         PGD and the joint (class + density) PGD
  jem/               JEM: model, SGLD sampler, JEMTrainer, SGLD purifier
bm4tc/analysis/    evaluating a trained model -> numbers; imports only core
  uq.py              attacks at every budget, detection, purification (UQEvaluation);
                     its per-batch work captured on CUDA (D92)
  purification.py    likelihood (gradient) and Gibbs purification
  ceiling.py         upper bounds on robust accuracy: test split, data law (D97)
  adaptive.py        attacks through purifier and detector (Defense, AdaptivePGD, DataStarts; D96, D156)
  privacy.py         membership inference, standalone, not in the pipeline (D1)
bm4tc/pipeline/    configs, files, runs
  config.py          the run-config schema (D25)
  data.py            datasets (generated, MNIST, UCR), splits, rescaling to a model's input range
  runs.py            studies, cells, jobs, run dirs, run.json, warm-start lookup
  stages.py          hpo, select, train, analyse, collect, prune, status
  analyse.py         the analysis parts of one run
  executor.py        the job pool (GPU slots, dependencies, logs)
  mps.py             NVIDIA MPS daemons for --mps launches (D90)
  metrics.py         metric keys: the only place they are built (D48, D64)
  tracking.py        log.json and W&B
  paths.py           BM4TC_DATA_ROOT
  figures/           paper figures and tables (D75)
bm4tc/__main__.py  the CLI
```

**Import rule** (D32, enforced by `tests/unit/test_import_rule.py`): `core` imports
neither `analysis` nor `pipeline`; `analysis` imports only `core`.

## 5. Configuration

```
configs/
  config.yaml        the run config: picks dataset, trainer preset, tracking
  defaults.yaml      study-level defaults: seeds (5), β ladder, AT radius, HPO space,
                     budgets, the analysis settings
  studies/           one file per study; studies/tests/ holds the seam studies
  papers/            paper manifests; papers/tests/ for the figures test
  dataset/           spirals, mnist12 (12x12), mnist (28x28), UCR time series, ...
  trainer/           nat.yaml, at.yaml (the PGD-AT preset)
  tracking/          online.yaml, disabled.yaml
```

Run-level constants (model, trainer) are dataclass defaults in the schema
(`bm4tc/pipeline/config.py`, `TrainConfig` in `core/train.py`, `CBMConfig` in
`core/model.py`, `JEMConfig` in `core/jem/train.py`). An unknown key anywhere fails
at composition (D25).

**A study file** (merged onto `defaults.yaml`; unknown keys fail):

```yaml
dataset: mnist12            # a configs/dataset/ option
regime: at                  # nat | at
model: mps                  # mps | jem (JEM: grid.embedding [raw])
init: warm                  # cold | warm; AT is always warm
warm_from: mnist12_nat      # default [jem_]{dataset}_nat
grid:                       # each axis overrides the default
  arch: [d3r20, d3r40]
  beta: [0, 0.25, 0.5]
  eps: [0.1]                # AT only; must be in budgets
config:                     # fixed run-config values, any schema key
  trainer.max_epoch: 100
archs:                      # per-arch run config over `config` (D82), e.g. memory
  d3r80: {trainer.micro_batch_size: 128}
hpo:                        # null: no HPO, the study fixes every hparam
  trials_per_param: 15      # default; a cell runs 15 trials per tuned hparam (D81)
  space:                    # merged onto defaults.yaml's (the lr)
    trainer.optimizer.kwargs.lr: {log: [1e-5, 1e-2]}
  pruning: {enabled: true, warmup: 0.5, startup_trials: 6}   # the defaults (D81)
hparams_from: {study: jem_mnist12_nat, params: [jem.sampler.step_size]}   # optional (D74)
analysis:
  sweep_purify: {enabled: true}
```

Each run's config is composed with the Hydra compose API in this order: the cell,
the embedding's settings, `config:`, inherited hparams, the selected hparams, the
seed. The result and its hash go into `run.json`.

## 6. The pipeline

```bash
python -m bm4tc hpo     <study>   # Optuna per cell, trials on the first seed, no checkpoints
python -m bm4tc select  <study>   # best trial per cell (argmin objective/valid) -> outputs/<study>/hparams.yaml
python -m bm4tc train   <study>   # every (cell, seed) with the selected hparams
python -m bm4tc analyse <study>   # every run on test -> analysis.json; the study's results.csv
python -m bm4tc run     <study>   # all four in order, skipping what is done
python -m bm4tc status  <study>   # per cell: trials, selected, trained, analysed; failed units with logs
python -m bm4tc prune   <study> --keep-one | --all | --old [--yes]
python -m bm4tc figures <paper> [--item NAME]
```

Options: `--cell legendre/d3r40/b0.5` and `--seed 3` (repeatable) narrow a stage;
`--gpus 0,1 --per-gpu 2` runs units in parallel (each pinned to a GPU via
`CUDA_VISIBLE_DEVICES`); `--mps` serves each GPU's units through its NVIDIA MPS daemon
(started if needed and left running), so CUDA-graph units share the GPU concurrently:
about 8 per GPU (D90); `--replace` archives finished results whose config changed
and redoes them.

**Execution** (D38, D66). Each unit (an HPO worker, one run's training, one run's
analysis) is a subprocess with its own log in `outputs/<study>/.logs/`. Units start
once their dependencies succeed. A failed unit skips what depends on it and the rest
goes on. Only one launch per study runs at a time (a lock file). Every stage resumes
after a crash or a closed terminal, because finished work is recognised on disk:

- **HPO**: one Optuna study per cell in `{cell}/hpo/journal.log`. A relaunch continues
  until `trials_per_param` × tuned hparams are finished (D62, D81). A trial reports
  `objective/valid` at each validation; after `warmup` of `max_epoch`, and once
  `startup_trials` are finished, it stops (PRUNED) when its best value is worse
  than the finished trials' median at that epoch. Pruned trials count as finished
  and are never selected.
- **train**: a run is finished when it has `run.json`. A relaunch skips it if its
  config hash is unchanged, restarts it if it never finished, and refuses to touch it
  if the config changed, unless `--replace` moves the old run to
  `outputs/<study>/.replaced/<date>/` (D58). A config key added later stays out of the
  hash while it holds the default it was added with (`HASH_NEUTRAL_DEFAULTS` in
  `bm4tc/pipeline/runs.py`, D212; every new key with a default goes there), so stored
  runs keep their hashes. The cost: a new job in a stored study runs today's code under
  that study's old hashes. In a Legendre `randn_eye` study (a new seed or rank) it starts
  from D131's init, which the stored runs did not have.
- **analyse**: each analysis part is cached in `analysis.json` under a hash of its
  settings, so changing one setting recomputes only the affected part (D63).

**Warm studies** (AT, JEM-AT) need their `warm_from` study trained first; launch them
in that order. The warm-start source of every run is recorded in its `run.json`.

**Run directory:**

```
outputs/<study>/<embedding>/<arch>/b<beta>[/eps<eps>]/
  hpo/journal.log, hpo/t<n>/       trials (curves only)
  s<seed>/
    run.json                       identity, warm start, git sha, times, result, config + hash
    models/model                   the selected checkpoint (prune deletes these)
    log.json                       per-epoch metrics
    analysis.json                  analysis parts, each with its settings hash
outputs/<study>/hparams.yaml       the selected hparams per cell, written by `select` only (D34, D134)
outputs/<study>/results.csv        one row per analysed run
outputs/<study>/analysis.yaml      the analysis settings behind it
outputs/<study>/.logs/             one log per unit, status.json
```

**Analysis parts** (`bm4tc/pipeline/analyse.py`, on the test split; settings in
`defaults.yaml` → `analysis`):

| Part | Computes |
|---|---|
| `clean` | accuracy, losses, the robust-accuracy ceilings without and with rejection: on the test split (two classes) and, under the pseudo-split `pop`, on the data law where it is known (spirals; D97) |
| `uq` | PGD at every budget (`analysis.attack`: 100 steps, 5 restarts, on a fixed 1000-point subsample; D149); detection at clean-percentile thresholds q (calibrated on valid, D2); likelihood purification at radius δ |
| `uq_joint` | the same under the joint attack on class and log p(x) (if `joint_attack`; off by default, D149) |
| `gibbs` / `sgld` | Gibbs (MPS) or SGLD (JEM) purification of the PGD examples, per number of sweeps (if `sweep_purify.enabled`) |
| `gradients` | the classifier's first-order steepness on the attack's points: margin, its fall per unit of L∞ budget, the share of that from features at the range's ends, the first-order flip budget (D169; seconds per run) |
| `adaptive` | attacks through the whole defence (D96, `notes:adaptive`): BPDA through likelihood purification (if `adaptive.enabled`, on the runs of `adaptive.seeds`) |
| `adaptive_det` | selective PGD through the detector, from the PGD example and from the nearest training point the detector accepts in another class (D156), and also confined to each image mask of `analysis.detector_masks` (D193); selective robust accuracy, a point under its lowest score (same runs as `adaptive`) |
| `adaptive_sweep` | BPDA + EOT through Gibbs or SGLD purification (D132; on the runs of `sweep_purify.adaptive_seeds`; eager) |

**Metric keys** (`quantity/split[/budget][/setting]`) are documented in
`bm4tc/pipeline/metrics.py`: e.g. `acc/test`, `rob/test/0.1`, `detect/test/0.1/q5`,
`purify/test/0.1/d0.1`, `purify_gibbs/test/0.1/k6`, `purify_adapt/test/0.1/d0.1`. Budget 0
means clean data (`detect/test/0/q5` is the false-positive rate).

**Prune** (D67) deletes checkpoints only: `--all`, or `--keep-one` (all but the first
seed's, which the figures and warm starts use), or `--old` (the `.replaced/` archive).
Results, curves and logs stay. It asks first unless `--yes`.

## 7. Figures

`python -m bm4tc figures paper` draws each item of `configs/papers/paper.yaml` into
`figures/journal/` (committed). An item names a kind and its models:

```yaml
mnist_headline:
  kind: table
  eps: 0.1                                  # fills {eps}; a list gives one output per budget
  models:                                   # each must select exactly one grid cell
    - {study: mnist_nat, where: {beta: 0.5}, label: "MPS $\\beta=0.5$"}
    - {study: jem_mnist_nat, where: {beta: 0.5}, label: "JEM $\\beta=0.5$"}
  metrics:
    - {key: acc/test, label: Clean, best: max}
    - {key: "purify/test/{eps}/d0.1", minus: "rob/test/{eps}", label: Gain}
```

| Kind | Draws | From |
|---|---|---|
| `curve` | a metric against `x`: `beta` (at ln(β/(1−β)), D86), `bond_dim`, or `{x}` inside the key (ε, sweeps); with `panels`, the same series once per dataset (`{data}` in the study), two radii per panel as markers ● ★, one legend | results.csv |
| `bars` | models × metrics at one budget | results.csv |
| `coverage` | accuracy on passed examples vs fraction passed, over q | results.csv |
| `table` | models × metrics, mean ± std, booktabs `.tex` | results.csv |
| `density` | p(c \| x) and p(x) over the input square (2-D data) | checkpoint |
| `samples` | class-conditional samples (images: per-class means) | checkpoint |
| `transfer` | PGD examples crafted on one model, purified by each | checkpoints |

Values are the mean and std over the cell's seeds. Checkpoint kinds use the study's
first seed. An item that fails (e.g. its study has not run) is reported and the
others are still drawn. The fields of each kind are in the docstrings of
`bm4tc/pipeline/figures/`.

## 8. Tests

```bash
pytest -q                     # everything, ~3 min (CPU and GPU)
pytest -q -m "not slow"       # without training
pytest tests/e2e -q           # the seams
python -m tests.bench.bench_train_step   # ms per training step, NAT and AT (not a test)
```

The **seam tests** (`tests/e2e/`) run tiny spirals studies (`configs/studies/tests/
seam_*`) through the CLI and pin their numbers: end-point metrics, and per-epoch
training curves to 1e-6. A refactor must keep them, or change a number on purpose in
its own commit, saying why (D26, D51). The seam studies run once per session and are
shared by the MPS seam, the JEM seam and the figures test.

## 9. Rules for changes

The code follows Ousterhout's *A Philosophy of Software Design*: deep modules,
information hidden in one place, no pass-through layers.

- **Pin before you change behaviour** (D26, D51). A refactor reproduces the seam
  numbers exactly; a deliberate change re-pins in its own commit, with the reason. Take
  "before" numbers from a `git worktree` of HEAD, not from a background run of code
  you are editing.
- **tensorkrowch first** (D30): tensor-network maths stays in `ConditionalBornMachine`
  on tensorkrowch nodes and contractions, not in plain torch elsewhere. The numerical
  core (contractions, `log_partition_function`, accumulate, sampling) changes only on
  its own track: a new contraction matches log|ψ|², log Z and their gradients on random
  models (overflowing ones included) to float tolerance, the seams re-pin in their own
  commit, and the gain is measured with `tests/bench/bench_train_step.py` and
  `profile_train_step.py` from a `git worktree` of HEAD.
- **The import rule** (D32, section 4) is enforced by a test.
- **One owner per convention:** metric keys are built only in
  `bm4tc/pipeline/metrics.py`, run paths only in `bm4tc/pipeline/runs.py`; nothing
  parses a path (runs are found by `run.json`).
- **Clean break** (D12): no compatibility shims for old run dirs, configs or CSVs; the
  tag `pre-ousterhout` has the old code.

## 10. Gotchas

- `tqdm` around a DataLoader (even disabled) and every extra pass over a loader
  consume a torch RNG draw; adding one moves every RNG-dependent number after it.
- A config field named like a dict method (`keys`, `items`) is unreachable as an
  attribute in OmegaConf.
- Generated datasets are cached in `$BM4TC_DATA_ROOT/.datasets/` under a name with
  every generation setting (D76); delete the file to regenerate it.
- `randn_eye` initialisation with a non-Fourier embedding rescales every data core
  (not the class core) by 1/φ₀(0), otherwise the initial amplitude underflows on long
  chains (D131, D190); use
  `init_method: canonical` for Hermite (set in `defaults.yaml`).
- Complex parameters need torch ≥ 2.1 (an Adam `foreach` bug produced NaNs before).
- A failed CUDA graph capture poisons the process in torch 2.1, so tests that may fail
  a capture run in a child process (`tests/unit/test_graphs.py`).
- tensorkrowch's `reset` reorders `parameters()`: compare parameters by name across a
  reset.
