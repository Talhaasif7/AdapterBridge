"""Phase 2 gate: the training code does what docs/theory.md says, on quadratics where L and μ are known."""
# ruff: noqa: E402

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn

from adapterbridge.chain import Chain, ChainConfig
from adapterbridge.core.chain_format import iter_layers, make_sketch, read_chain, sample_side
from adapterbridge.core.factors import read_tensors


class Quadratic:
    """f(W) = ½ <W - W*, P (W - W*) Q> with P, Q positive definite, minimum 0 at W*.

    The Hessian is Q ⊗ P, so L = λmax(P)·λmax(Q) and μ = λmin(P)·λmin(Q), and strong convexity gives
    the PL inequality with the same μ.
    """

    def __init__(self, m, n, seed=0, low=0.5, target=None):
        rng = np.random.default_rng(seed)

        def spd(d):
            q = np.linalg.qr(rng.normal(size=(d, d)))[0]
            return torch.from_numpy(q @ np.diag(np.linspace(low, 1.0, d)) @ q.T)

        self.P, self.Q = spd(m), spd(n)
        self.L, self.mu = 1.0, low * low
        self.start = torch.from_numpy(rng.normal(size=(m, n)))
        self.target = self.start + (torch.from_numpy(rng.normal(size=(m, n))) if target is None else target)

    def value(self, W):
        D = W - self.target
        return 0.5 * (D * (self.P @ D @ self.Q)).sum()

    def gradient(self, W):
        return self.P @ (W - self.target) @ self.Q

    def model(self):
        m, n = self.start.shape
        layer = nn.Linear(n, m, bias=False, dtype=torch.float64)
        layer.weight.data = self.start.clone()
        return nn.Sequential(layer)

    def loss(self, model):
        """Goes through forward(): the identity matrix as input gives W^T as output."""
        return self.value(model(torch.eye(self.start.shape[1], dtype=torch.float64)).T)


def config(method="bernoulli", **changes):
    settings = dict(method=method, target_modules=["0"], r=2, alpha=4.0, block_steps=1)
    return ChainConfig(**{**settings, **changes})


def train(problem, cfg, steps, lr, optimizer=torch.optim.SGD):
    """Return the loss before every step and after the last, and the chain."""
    model = problem.model()
    chain = Chain(model, cfg)
    opt = optimizer(chain.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        loss = problem.loss(model)
        losses.append(loss.item())
        loss.backward()
        opt.step()
        opt.zero_grad()
        chain.step(opt)
    return [*losses, problem.loss(model).item()], chain


# ---------------------------------------------------------------- theory


@pytest.mark.parametrize("p", [1.0, 0.0])
@pytest.mark.parametrize("sketch", ["orthonormal", "gaussian"])
def test_one_step_is_a_projected_gradient_step(p, sketch):
    """From zero, one GD step with rate η gives ΔW = -η(α/r)²·B Bᵀ ∇f, or -η(α/r)²·∇f Aᵀ A.

    With orthonormal columns B Bᵀ is the projection H_B, so γ = η(α/r)². With a Gaussian sketch it is not.
    """
    problem, lr, r, alpha = Quadratic(7, 5), 0.05, 2, 4.0
    _, chain = train(problem, config(p=p, sketch=sketch, gaussian_std=0.4), 1, lr)
    gradient, change = problem.gradient(problem.start), chain.layers["0"].weight - problem.start
    gamma = lr * (alpha / r) ** 2
    side, dim = ("B", 7) if p == 1.0 else ("A", 5)
    S = torch.from_numpy(make_sketch(0, 0, "0", side, dim, r, sketch, 0.4)).double()
    S = S if side == "B" else S.T
    H = S @ torch.linalg.pinv(S.T @ S) @ S.T
    projected = -gamma * (H @ gradient if side == "B" else gradient @ H)
    gram = -gamma * (S @ S.T @ gradient if side == "B" else gradient @ S @ S.T)
    torch.testing.assert_close(change, gram, rtol=1e-10, atol=1e-12)
    error = (torch.linalg.norm(change - projected) / torch.linalg.norm(projected)).item()
    assert error < 1e-5 if sketch == "orthonormal" else error > 0.1


@pytest.mark.parametrize("p", [1.0, 0.0, 0.5])
def test_full_rank_sketches_give_full_gradient_descent(p):
    """Needs r = m on the left and r = n on the right, so a mixed p needs a square W."""
    problem, lr = Quadratic(5, 5), 0.2
    losses, chain = train(problem, config(p=p, r=5, alpha=5.0), 30, lr)
    W = problem.start.clone()
    for _ in range(30):
        W -= lr * problem.gradient(W)
    torch.testing.assert_close(chain.layers["0"].weight.detach(), W, rtol=1e-5, atol=1e-6)
    assert losses[-1] == pytest.approx(problem.value(W).item(), rel=1e-4)


@pytest.mark.parametrize("p,r,m,n", [(1.0, 1, 6, 4), (0.0, 2, 6, 4), (0.5, 1, 6, 4), (0.3, 2, 5, 5)])
def test_mean_loss_stays_under_the_theoretical_bound(p, r, m, n):
    """E f(W^T) - f* <= (1 - γ·μ·λ_min)^T · (f(W⁰) - f*), λ_min = p·r/m + (1-p)·r/n, γ = 1/L."""
    problem, steps, seeds = Quadratic(m, n), 25, 40
    gamma = 1 / problem.L
    runs = np.array([train(problem, config(p=p, r=r, alpha=float(r), seed=s), steps, gamma)[0] for s in range(seeds)])
    lam = p * r / m + (1 - p) * r / n
    bound = (1 - gamma * problem.mu * lam) ** np.arange(steps + 1) * runs[0, 0]
    standard_error = runs.std(axis=0, ddof=1) / np.sqrt(seeds)
    assert np.all((runs.mean(axis=0) <= bound + 3 * standard_error)[1:])  # both sides are f(W⁰) - f* at step 0
    assert runs[:, -1].mean() < 0.7 * runs[0, 0]  # the bound is not met by standing still


@pytest.mark.parametrize("p,r,m,n", [(1.0, 1, 6, 4), (0.0, 1, 6, 4), (0.5, 2, 6, 4)])
def test_the_bound_is_exact_when_the_hessian_is_the_identity(p, r, m, n):
    """With L = μ = γ = 1 one block gives E f(W¹) = (1 - λ_min)·f(W⁰), so a wrong constant shows on either side."""
    problem = Quadratic(m, n, low=1.0)
    ratios = []
    for seed in range(600):
        losses, _ = train(problem, config(p=p, r=r, alpha=float(r), seed=seed), 1, 1.0)
        ratios.append(losses[1] / losses[0])
    standard_error = np.std(ratios, ddof=1) / np.sqrt(len(ratios))
    assert standard_error < 0.01
    assert np.mean(ratios) == pytest.approx(1 - (p * r / m + (1 - p) * r / n), abs=4 * standard_error)


def test_lora_stalls_where_chains_keep_improving():
    """The target update has rank 4. LoRA with r = 1 cannot go below the best rank-1 fit."""
    rng = np.random.default_rng(5)
    q1, q2 = (np.linalg.qr(rng.normal(size=(8, 4)))[0] for _ in range(2))
    problem = Quadratic(8, 8, low=1.0, target=torch.from_numpy(q1 @ np.diag([4.0, 3.0, 2.0, 1.0]) @ q2.T))
    # With P = Q = I the loss is ½||ΔW - target||_F², so Eckart-Young gives the best rank-1 value.
    best_rank_1 = 0.5 * (3.0**2 + 2.0**2 + 1.0**2)
    lora, _ = train(problem, config("lora", r=1, alpha=1.0, block_steps=None), 400, 0.1)
    assert lora[-1] == pytest.approx(best_rank_1, rel=1e-3)
    cola, _ = train(problem, config("cola", r=1, alpha=1.0, block_steps=100), 600, 0.1)
    rac, _ = train(problem, config("rac", p=1.0, r=1, alpha=1.0), 100, 1.0)
    bernoulli, _ = train(problem, config("bernoulli", p=0.5, r=1, alpha=1.0), 100, 1.0)
    assert max(cola[-1], rac[-1], bernoulli[-1]) < 0.01 * best_rank_1


# ---------------------------------------------------------------- bookkeeping


def test_bernoulli_with_p_0_and_1_is_rac_lora():
    problem = Quadratic(6, 4)
    for p in (0.0, 1.0):
        a, b = (train(problem, config(m, p=p, block_steps=3), 12, 0.1)[0] for m in ("rac", "bernoulli"))
        assert a == b


@pytest.mark.parametrize("method,p", [("rac", 1.0), ("rac", 0.0), ("bernoulli", 0.5), ("cola", 0.0)])
def test_blocks(method, p):
    """A restart leaves the model unchanged, the frozen factor never moves, and both facts reach the saved chain."""
    problem = Quadratic(6, 4)
    model = problem.model()
    chain = Chain(model, config(method, p=p, block_steps=5, seed=3))
    opt = torch.optim.AdamW(chain.parameters(), lr=0.01, weight_decay=0.1)
    layer = chain.layers["0"]
    for t in range(6):
        side = sample_side(3, t, p)
        sketch = make_sketch(3, t, "0", side, 6 if side == "B" else 4, 2, "orthonormal")
        for _ in range(5):
            sampled, trained = (layer.chain_B, layer.chain_A) if side == "B" else (layer.chain_A, layer.chain_B)
            if method != "cola":
                assert np.array_equal(sampled.detach().numpy(), sketch)
            problem.loss(model).backward()
            assert (sampled.grad is None) == (method != "cola") and trained.grad is not None
            opt.step()
            opt.zero_grad()
            before = problem.loss(model).item()
            chain.step(opt)
            assert problem.loss(model).item() == pytest.approx(before, rel=1e-12)
        assert not opt.state.get(layer.chain_A) and not opt.state.get(layer.chain_B)
    frozen = {sample_side(3, t, p) for t in range(6)}
    assert frozen == ({"A", "B"} if method == "bernoulli" else {"B" if p == 1.0 else "A"})


def test_the_optimizer_reset_can_be_switched_off():
    problem = Quadratic(6, 4)
    for reset in (True, False):
        model = problem.model()
        chain = Chain(model, config("rac", block_steps=2, reset_optimizer=reset))
        opt = torch.optim.Adam(chain.parameters())
        for _ in range(2):
            problem.loss(model).backward()
            opt.step()
            chain.step(opt)
        assert bool(opt.state.get(chain.layers["0"].chain_B)) is not reset


@pytest.mark.parametrize(
    "method,p,steps", [("bernoulli", 0.5, 12), ("cola", 0.0, 14), ("lora", 0.0, 7), ("rac", 1.0, 11)]
)
def test_the_saved_chain_is_the_weight_change(tmp_path, method, p, steps):
    problem = Quadratic(6, 4)
    _, chain = train(problem, config(method, p=p, block_steps=None if method == "lora" else 4), steps, 0.1)
    chain.save(tmp_path / "running")
    model = chain.finish()
    chain.save(tmp_path / "finished")
    assert type(model[0]) is nn.Linear
    change = (model[0].weight - problem.start).detach().numpy()
    for folder in ("running", "finished"):
        (layer,) = iter_layers(tmp_path / folder)
        np.testing.assert_allclose(layer.scale * layer.B @ layer.A, change, rtol=1e-9, atol=1e-12)
    spec, _ = read_chain(tmp_path / "finished")
    assert sum(b.steps for b in spec.blocks) == steps
    if method in ("rac", "bernoulli"):
        assert all(len(read_tensors(tmp_path / "finished" / b.file)) == 1 for b in spec.blocks)


@pytest.mark.parametrize("method", ["cola", "bernoulli"])
@pytest.mark.parametrize("stop", [8, 10])  # at a block's end, and inside a block
def test_resuming_reproduces_the_run_bit_for_bit(tmp_path, method, stop):
    problem = Quadratic(6, 4)
    cfg = config(method, p=0.5 if method == "bernoulli" else 0.0, block_steps=4)

    def advance(model, chain, opt, steps):
        for _ in range(steps):
            problem.loss(model).backward()
            opt.step()
            opt.zero_grad()
            chain.step(opt)

    model = problem.model()
    chain = Chain(model, cfg)
    opt = torch.optim.AdamW(chain.parameters(), lr=0.01)
    advance(model, chain, opt, stop)
    chain.save(tmp_path / "chain")
    torch.save(opt.state_dict(), tmp_path / "opt.pt")
    advance(model, chain, opt, 9)

    model2 = problem.model()
    chain2 = Chain.load(model2, tmp_path / "chain")
    opt2 = torch.optim.AdamW(chain2.parameters(), lr=0.01)
    opt2.load_state_dict(torch.load(tmp_path / "opt.pt"))
    assert chain2.total_steps == stop
    advance(model2, chain2, opt2, 9)
    for a, b in zip(model.state_dict().values(), model2.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="not the base weights"):
        Chain.load(Quadratic(6, 4, seed=1).model(), tmp_path / "chain")


def test_one_draw_decides_the_side_for_every_layer():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    chain = Chain(model, config(target_modules=["0", "1"], p=0.5))
    opt = torch.optim.SGD(chain.parameters(), lr=0.1)
    seen = set()
    for _ in range(20):
        sides = {layer.frozen for layer in chain.layers.values()}
        assert len(sides) == 1
        seen |= sides
        chain.step(opt)
    assert seen == {"A", "B"}


# ---------------------------------------------------------------- refusals


def test_quantized_bases_are_refused():
    class Linear4bit(nn.Linear):
        pass

    with pytest.raises(NotImplementedError, match="not supported yet"):
        Chain(nn.Sequential(Linear4bit(4, 4)), config())
    model = nn.Sequential(nn.Linear(4, 4))
    model.is_quantized = True
    with pytest.raises(NotImplementedError, match="4-bit"):
        Chain(model, config())


def test_other_unsupported_models_are_refused():
    with pytest.raises(ValueError, match="autocast"):
        Chain(nn.Sequential(nn.Linear(4, 4)).to(torch.bfloat16), config())
    with pytest.raises(NotImplementedError, match="Embedding"):
        Chain(nn.Sequential(nn.Embedding(4, 4)), config())
    with pytest.raises(ValueError, match="no layer matches"):
        Chain(nn.Sequential(nn.Linear(4, 4)), config(target_modules=["q_proj"]))
    tied = nn.Sequential(nn.Embedding(4, 4), nn.Linear(4, 4, bias=False))
    tied[1].weight = tied[0].weight
    with pytest.raises(ValueError, match="shares its weight"):
        Chain(tied, config(target_modules=["1"]))


@pytest.mark.parametrize(
    "settings",
    [
        dict(method="lora", block_steps=5),
        dict(method="cola", block_steps=None),
        dict(method="bernoulli", block_steps=None),
        dict(method="rac", p=0.5),
        dict(method="cola", p=0.5),
        dict(p=1.5),
        dict(rank=4),
    ],
)
def test_inconsistent_settings_are_refused(settings):
    with pytest.raises(ValueError):
        config(**settings)


def test_saving_warns_about_parameters_the_chain_does_not_hold(tmp_path):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    chain = Chain(model, config())
    with pytest.raises(RuntimeError, match="nothing was trained"):
        chain.save(tmp_path / "chain")
    model[1].weight.requires_grad_(True)
    chain.step(torch.optim.SGD(chain.parameters(), lr=0.1))
    with pytest.warns(UserWarning, match=r"1\.weight"):
        chain.save(tmp_path / "chain")
