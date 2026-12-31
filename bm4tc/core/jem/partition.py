"""log Z of a JEM by annealed importance sampling (AIS, Neal 2001).

The JEM's score f(x) = logsumexp_c f(x, c) is log p(x) + log Z. AIS moves chains from the
uniform density on the input box to p through the densities ∝ exp(t·f), t from 0 to 1, and
averages the weights they collect. The average is an unbiased estimate of Z, so its log is
low on average, by less the more temperatures there are: a short run makes the model's
likelihood look too high, never (up to noise) too low.

The moves are Hamiltonian Monte Carlo with walls: a leapfrog trajectory that leaves the box is
reflected back, which keeps the volume and can be reversed, so exp(t·f) on the box stays
invariant. Data sit on the walls (MNIST's background), so proposals must be able to reach them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class AISConfig:
    chains: int = 128              # 50 temperatures gave log Z to 0.06 nats of 200 on three trained
    temperatures: int = 50         # 144-pixel JEMs (beta 0.1, 0.5, 0.9)
    leapfrog: int = 5
    step_size: float = 0.1         # the first step; adapted to TARGET_ACCEPTANCE along the way
    seed: int = 12345


TARGET_ACCEPTANCE = 0.8


def _reflect(x, momentum, lo, hi):
    """x folded back into [lo, hi]; the momentum of an odd number of folds is reversed."""
    width = hi - lo
    phase = torch.remainder(x - lo, 2 * width)
    odd = phase > width
    return lo + torch.where(odd, 2 * width - phase, phase), torch.where(odd, -momentum, momentum)


def log_partition(model, cfg: AISConfig, device) -> float:
    """The AIS estimate of log ∫ exp(f(x)) dx over the model's input box, in the units of the
    MPS's log Z. Seeded by ``cfg.seed``; the global random state is left as it was."""
    lo, hi = model.input_range
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    shape = (cfg.chains, model.data_dim)
    rand = lambda: torch.rand(shape, device=device, generator=generator)
    randn = lambda: torch.randn(shape, device=device, generator=generator)

    def score_and_grad(x):
        x = x.detach().requires_grad_(True)
        score = model.marginal_score(x)
        return score.detach(), torch.autograd.grad(score.sum(), x)[0]

    was_training = model.training
    model.eval()
    x = lo + (hi - lo) * rand()
    score, grad = score_and_grad(x)
    log_weight, step = torch.zeros(cfg.chains, device=device, dtype=torch.float64), cfg.step_size
    for k in range(1, cfg.temperatures + 1):
        t = k / cfg.temperatures
        log_weight += score.double() / cfg.temperatures
        momentum = randn()
        new, new_score, new_grad, p = x, score, grad, momentum
        for _ in range(cfg.leapfrog):
            p = p + 0.5 * step * t * new_grad
            new, p = _reflect(new + step * p, p, lo, hi)
            new_score, new_grad = score_and_grad(new)
            p = p + 0.5 * step * t * new_grad
        log_accept = t * (new_score - score) + 0.5 * (momentum.square() - p.square()).sum(1)
        accept = torch.rand(cfg.chains, device=device, generator=generator).log() < log_accept
        x = torch.where(accept[:, None], new, x)
        score, grad = torch.where(accept, new_score, score), torch.where(accept[:, None], new_grad, grad)
        step *= math.exp(0.1 * (accept.float().mean().item() - TARGET_ACCEPTANCE))
        step = min(step, hi - lo)
    model.train(was_training)
    log_mean_weight = torch.logsumexp(log_weight, 0).item() - math.log(cfg.chains)
    return model.data_dim * math.log(hi - lo) + log_mean_weight
