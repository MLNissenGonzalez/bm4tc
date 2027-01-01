"""JEM in bm4tc.core.jem: model, sampler and trainer.

The logits are pinned from before Phase 6 (commit 2f0ce4b4); the sampler and the trainer were
re-pinned with the restart of the chains (see EPOCHS).
"""
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bm4tc.core.interface import class_probabilities, log_px, nll
from bm4tc.core.jem.model import (JEMMLP, JEMModelConfig, matched_width,
                                  mlp_parameter_count, mps_parameter_count)
from bm4tc.core.jem.sampler import ReplayBuffer, SGLDConfig, SGLDSampler
from bm4tc.core.jem.partition import AISConfig, log_partition
from bm4tc.core.jem.train import JEMConfig, JEMTrainer
from bm4tc.core.objective import OptimizerConfig
from bm4tc.core.train import TrainConfig

CPU = torch.device("cpu")


def small(seed=0):
    torch.manual_seed(seed)
    return JEMMLP(JEMModelConfig(hidden_dims=[8, 8]), data_dim=4, num_classes=3)


def test_matching_r20_real_degrees_of_freedom():
    target = 2 * mps_parameter_count(144, 3, 20, 10)
    assert target == 349_040
    width = matched_width(target, 144, 10)
    assert width == 518
    model = JEMMLP(JEMModelConfig(match_in_dim=3, match_bond_dim=20), 144, 10)
    assert model.hidden_dims == [518, 518]
    assert model.count_parameters() == mlp_parameter_count(144, [518, 518], 10)
    assert abs(model.count_parameters() - target) < abs(
        mlp_parameter_count(144, [519, 519], 10) - target)


def test_interface():
    model = small()
    x, y = torch.rand(5, 4) * 2 - 1, torch.tensor([0, 1, 2, 0, 1])
    f = model(x)
    assert torch.equal(model.log_joint(x), f)
    torch.testing.assert_close(log_px(model, x), torch.logsumexp(f, -1))
    torch.testing.assert_close(class_probabilities(model, x), f.softmax(-1))
    torch.testing.assert_close(nll(model, x, y), torch.nn.functional.cross_entropy(f, y))


def test_pinned_logits_and_sgld():
    model = small()
    x = torch.linspace(-1, 1, 12).reshape(3, 4)
    torch.testing.assert_close(model(x).flatten(), torch.tensor([
        0.058306559920310974, -0.3149015009403229, 0.09663770347833633,
        0.02477501705288887, -0.00039057619869709015, 0.028788279742002487,
        -0.0054853446781635284, 0.08444949984550476, -0.03414660692214966]), rtol=0, atol=1e-7)
    sampler = SGLDSampler(SGLDConfig(num_steps=5, step_size=0.1, noise_std=0.01, buffer_size=16),
                          ReplayBuffer(16, 4, model.input_range, seed=0))
    torch.manual_seed(1)
    torch.testing.assert_close(sampler.sample_training(model, 4, "cpu").flatten(), torch.tensor([
        0.1388111114501953, -0.14645300805568695, 0.2840004563331604, 0.04942557215690613,
        -0.7465163469314575, -0.5588380098342896, 0.6308173537254333, 0.567107081413269,
        -0.45225560665130615, 0.001027795486152172, 0.6123890280723572, 0.9865741729736328,
        -0.6065918803215027, -0.5022276043891907, -0.699862003326416, -0.9197969436645508]),
        rtol=0, atol=1e-7)


def _loaders():
    torch.manual_seed(0)
    X = torch.rand(64, 4) * 2 - 1
    Y = (X.sum(1) > 0).long() + (X[:, 0] > 0.5).long()
    train = DataLoader(TensorDataset(X[:48], Y[:48]), batch_size=16, shuffle=True)
    valid = DataLoader(TensorDataset(X[48:], Y[48:]), batch_size=16)
    return train, valid


def _trainer(beta, evasion=None, max_epoch=3, save=False):
    train, valid = _loaders()
    model = small()
    cfg = TrainConfig(beta=beta, max_epoch=max_epoch, batch_size=16, patience=10,
                      evasion=evasion, save=save,
                      optimizer=OptimizerConfig(name="adam", kwargs={"lr": 1e-2, "weight_decay": 0.0}))
    jem = JEMConfig(
        sampler=SGLDConfig(num_steps=5, step_size=0.1, noise_std=0.01, buffer_size=32),
        log_Z=AISConfig(chains=64, temperatures=20), energy_l2=1e-2, grad_clip=10.0, input_noise_std=0.01)
    return JEMTrainer(model, cfg, jem, train, valid, CPU, seed=0)


# beta 0.5, 3 epochs: (objective + penalty on train, loss_dis/valid, objective/valid,
# acc/valid). Re-pinned when the replay buffer's restarts began to work, the penalty took the
# generative term's weight and log Z came from annealed importance sampling.
EPOCHS = [
    (0.6297136043819288, 0.9958436489105225, 0.8781010389328003, 0.6875),
    (0.5829477869750311, 0.924048900604248, 0.8349060535430908, 0.625),
    (0.5408061100946119, 0.8584572076797485, 0.7951596856117249, 0.625),
]


def test_natural_epochs_are_pinned():
    log = []
    _trainer(0.5).train(on_epoch_end=lambda e, r: log.append(r))
    assert len(log) == 3
    for record, (train, dis, objective, acc) in zip(log, EPOCHS):
        t, v = record["train"], record["valid"]
        assert t["objective"] + t["penalty"] == pytest.approx(train, rel=1e-5)
        assert v["loss_dis"] == pytest.approx(dis, rel=1e-5)
        assert v["objective"] == pytest.approx(objective, rel=1e-5)
        assert v["acc"] == acc


def test_beta_zero_has_no_generative_term():
    log = []
    _trainer(0.0, max_epoch=2).train(on_epoch_end=lambda e, r: log.append(r))
    v = log[-1]["valid"]
    assert v["loss_x"] != v["loss_x"]          # nan: no SGLD at beta 0
    assert v["objective"] == v["loss_dis"]
    assert log[-1]["train"]["penalty"] == 0.0


def test_restarted_chains_are_uniform_and_the_others_stay():
    buffer = ReplayBuffer(5000, 4, (-1.0, 1.0))
    buffer.data.fill_(0.5)                                # a value no uniform draw gives
    torch.manual_seed(0)
    for probability in (0.0, 0.05, 1.0):
        samples, _ = buffer.initial(20000, probability, "cpu")
        restarted = (samples != 0.5).any(1)
        assert restarted.float().mean() == pytest.approx(probability, abs=0.01)
        if probability == 1.0:
            assert samples.min() < -0.99 and samples.max() > 0.99 and abs(samples.mean()) < 0.01


def test_penalty_vanishes_with_beta():
    """The penalty has the generative term's weight, so beta 0 is the limit of small beta."""
    x, y = _loaders()[0].dataset.tensors
    penalties = []
    for beta in (0.5, 0.05):
        torch.manual_seed(0)
        penalties.append(_trainer(beta)._objective(x, y, 0.0)[1].item())
    assert penalties[0] == pytest.approx(10 * penalties[1], rel=1e-5) and penalties[0] > 0


def test_log_partition_against_a_grid():
    model = JEMMLP(JEMModelConfig(hidden_dims=[16, 16]), data_dim=2, num_classes=3)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(2.0)
        edges = torch.linspace(-1, 1, 401)
        grid = (edges[1:] + edges[:-1]) / 2
        exact = torch.logsumexp(model.marginal_score(torch.cartesian_prod(grid, grid)), 0) \
            + 2 * (edges[1] - edges[0]).log()
    state = torch.random.get_rng_state()
    assert log_partition(model, AISConfig(chains=2000), "cpu") == pytest.approx(exact.item(), abs=0.05)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_log_partition_takes_the_higher_estimate():
    """Peaked scores and few temperatures: the estimate from the uniform density is far too low, and
    the one from samples of p keeps log Z from being underestimated."""
    class Peak:
        input_range, data_dim, training = (-1.0, 1.0), 20, False

        def eval(self): ...
        def train(self, mode): ...

        def marginal_score(self, x):
            return -200 * (x - 0.3).square().sum(-1)

    exact = 10 * math.log(math.pi / 200)
    cfg = AISConfig(temperatures=10, chains=256)
    torch.manual_seed(0)
    samples = 0.3 + torch.randn(256, 20) / 20
    assert log_partition(Peak(), cfg, "cpu") < exact - 5
    assert log_partition(Peak(), cfg, "cpu", samples) > exact - 1
    fine = AISConfig(temperatures=2000, chains=256)
    assert log_partition(Peak(), fine, "cpu", samples) == pytest.approx(exact, abs=1.0)


def test_log_partition_of_a_product_density_with_mass_at_the_wall():
    """144 features, each with density ∝ exp(3·exp(-(x + 1) / 0.5)) (MNIST's background sits at
    -1): log Z is 144 one-dimensional integrals."""
    class Product:
        input_range, data_dim, training = (-1.0, 1.0), 144, False

        def eval(self): ...
        def train(self, mode): ...

        def marginal_score(self, x):
            return (3 * torch.exp(-(x + 1) / 0.5)).sum(-1)

    x = torch.linspace(-1, 1, 20001, dtype=torch.float64)
    exact = 144 * torch.trapezoid(torch.exp(3 * torch.exp(-(x + 1) / 0.5)), x).log().item()
    got = log_partition(Product(), AISConfig(temperatures=400), "cpu")
    assert got == pytest.approx(exact, abs=1.0)
    assert abs(exact - 144 * math.log(2)) > 50            # far from the uniform density


def test_at_selects_on_objective_and_saves(tmp_path):
    evasion = {"method": "PGD", "eps_rel": [0.1], "num_steps": 3}
    trainer = _trainer(0.5, evasion=evasion, max_epoch=2, save=True)
    log = []
    trainer.train(on_epoch_end=lambda e, r: log.append(r), output_dir=tmp_path)
    v = log[-1]["valid"]
    assert set(v["rob"]) == {0.1} and "loss_adv" in v
    assert "eps_rel" in log[-1]["train"]
    loaded, extra = JEMMLP.load(str(tmp_path / "model"))
    for a, b in zip(loaded.state_dict().values(), trainer.model.state_dict().values()):
        assert torch.equal(a, b.cpu())
    assert torch.equal(extra["replay_buffer"]["data"], trainer.sampler.buffer.data)


def test_sgld_purification_moves_within_each_sweep():
    from bm4tc.core.jem.purification import SGLDPurification
    model = small()
    x = torch.rand(10, 4) * 1.6 - 0.8
    purifier = SGLDPurification(step_rel=0.05, steps=10, step_size=0.5, noise_std=0.01,
                                batch_size=4)
    snaps = purifier.purify_snapshots(model, x, [1, 3], "cpu")
    x1, s1 = snaps[1]
    x3, s3 = snaps[3]
    assert (x1 - x).abs().max() <= 0.1 + 1e-6          # radius 0.05 · width 2
    assert (x3 - x).abs().max() <= 0.3 + 1e-6          # re-centred every sweep
    assert (x1 - x).abs().max() > 0.01 and not torch.equal(x1, x3)
    torch.testing.assert_close(s1, log_px(model, x1).detach())


def test_sgld_purification_without_a_ball_stays_in_the_input_range():
    """D132: step_rel None, no ball around the sweep's start, only the range."""
    from bm4tc.core.jem.purification import SGLDPurification
    model = small()
    x = torch.rand(10, 4) * 1.6 - 0.8
    purifier = SGLDPurification(step_rel=None, steps=10, step_size=0.5, noise_std=0.01,
                                batch_size=4)
    x1, _ = purifier.purify_snapshots(model, x, [1], "cpu")[1]
    lo, hi = model.input_range
    assert (x1 - x).abs().max() > 0.1                  # past the ball of the test above
    assert lo <= x1.min() and x1.max() <= hi
