"""Test cho 15 kata. ``KATA_SOLUTIONS=1`` để chạy với bài mẫu."""

import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mini import trace as mj

HERE = Path(__file__).parent
FILE = HERE / ("solutions/bai_mau.py" if os.environ.get("KATA_SOLUTIONS") else "bai_lam.py")
spec = importlib.util.spec_from_file_location("bai", FILE)
bai = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bai)


def rand(*shape, seed=0):
    return torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))


def test_01_autograd_so():
    V = bai.kata_01_autograd_so
    a, b = V(2.0), V(3.0)
    d = a * b + a
    d.backward()
    assert (d.data, a.grad, b.grad) == (8.0, 4.0, 2.0)

    z = [V(2.0), V(1.0), V(0.0)]  # cross-entropy, nhãn 0: gradient là p - y
    loss = z[0] * V(-1.0) + (z[0].exp() + z[1].exp() + z[2].exp()).log()
    loss.backward()
    p = np.exp([2.0, 1.0, 0.0]) / np.exp([2.0, 1.0, 0.0]).sum()
    assert np.allclose([v.grad for v in z], p - [1, 0, 0])

    x = y = V(1.0)
    for _ in range(3000):  # đồ thị dài
        y = y + V(0.0)
    y.backward()
    assert x.grad == 1.0


def test_02_unbroadcast():
    f, grad = bai.kata_02_unbroadcast, np.arange(24.0).reshape(2, 3, 4)
    for shape in [(2, 3, 4), (3, 4), (4,), (1, 4), (3, 1), (2, 1, 1), (1,), ()]:
        x = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
        x.broadcast_to(2, 3, 4).backward(torch.tensor(grad))
        out = np.asarray(f(grad, shape))
        assert out.shape == shape and np.allclose(out, x.grad)


def test_03_cross_entropy():
    logits, target = rand(6, 5) * 200, torch.tensor([0, 4, -100, 2, 2, -100])
    logits.requires_grad_()
    ours, theirs = bai.kata_03_cross_entropy(logits, target), F.cross_entropy(logits, target)
    assert torch.allclose(ours, theirs)
    g1, g2 = (torch.autograd.grad(v, logits)[0] for v in (ours, theirs))
    assert torch.allclose(g1, g2)
    big = torch.tensor([[1000.0, 0.0]])
    assert bai.kata_03_cross_entropy(big, torch.tensor([1])).item() == pytest.approx(1000.0)


def test_04_layer_norm():
    x, w, b = rand(2, 3, 8), rand(8, seed=1), rand(8, seed=2)
    assert torch.allclose(bai.kata_04_layer_norm(x, w, b), F.layer_norm(x, (8,), w, b))
    assert bai.kata_04_layer_norm(torch.ones(2, 8), w, b).isfinite().all()


def reference_attention(x, qkv, out, heads):
    B, T, dim = x.shape
    q, k, v = (x @ qkv).view(B, T, 3, heads, -1).permute(2, 0, 3, 1, 4)
    h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return h.transpose(1, 2).reshape(B, T, dim) @ out


def test_05_attention():
    x, qkv, out = rand(2, 5, 8), rand(8, 24, seed=1), rand(8, 8, seed=2)
    for heads in (1, 2, 4):
        ours = bai.kata_05_attention(x, qkv, out, heads)
        assert torch.allclose(ours, reference_attention(x, qkv, out, heads))


def test_06_adam():
    start = [rand(3, 2), rand(4, seed=1), rand(3, seed=3), rand(2, seed=2)]
    ours = [torch.nn.Parameter(p.clone()) for p in start]
    theirs = [torch.nn.Parameter(p.clone()) for p in start]
    settings = {"lr": 0.05, "betas": (0.8, 0.95), "weight_decay": 0.1}
    mine, real = bai.kata_06_adam(ours, **settings), torch.optim.AdamW(theirs, **settings)
    for step in range(1, 6):
        used = (
            2 if step < 3 else 3
        )  # tham số thứ ba tới bước 3 mới có gradient, thứ tư không bao giờ
        for optimizer, params in ((mine, ours), (real, theirs)):
            optimizer.zero_grad()
            sum((p**4).sum() for p in params[:used]).backward()
            optimizer.step()
    assert all(torch.allclose(a, b) for a, b in zip(ours, theirs, strict=True))
    assert all(p.is_leaf for p in ours)


def test_07_linear():
    inputs = [t.requires_grad_() for t in (rand(4, 3), rand(3, 2, seed=1), rand(2, seed=2))]
    f = bai.kata_07_linear.apply
    x, w, b = inputs
    assert torch.allclose(f(x, w, b), x @ w + b)
    assert "kata_07" in f(x, w, b).grad_fn.name()
    assert torch.autograd.gradcheck(f, inputs)


def test_08_checkpoint():
    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Dropout(0.5), torch.nn.Tanh())
    x = torch.randn(4, 8, requires_grad=True)
    results = []
    for wrapped in (lambda x: block(x), lambda x: bai.kata_08_checkpoint(block, x)):
        block.zero_grad()
        x.grad = None
        torch.manual_seed(1)
        y = wrapped(x)
        torch.rand(5)  # có người khác rút số ngẫu nhiên ở giữa
        (y**2).sum().backward()
        results.append((y.detach(), x.grad.clone(), block[0].weight.grad.clone()))
    assert all(torch.allclose(a, b) for a, b in zip(*results, strict=True))

    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        bai.kata_08_checkpoint(block, x)
    assert len(kept) <= 1, "chỉ được giữ lại input"


def test_09_dem_phep_tinh():
    def f(x):
        return mj.mul(mj.sin(x), x)

    assert bai.kata_09_dem_phep_tinh(f, 2.0) == {"sin": 1, "mul": 1}
    counts = bai.kata_09_dem_phep_tinh(mj.grad(f), 2.0)
    assert counts["cos"] == 1 and counts["mul"] > 1


def test_10_kv_cache():
    x, qkv, out = rand(2, 6, 8), rand(8, 24, seed=1), rand(8, 8, seed=2)
    whole = reference_attention(x, qkv, out, 2)
    for sizes in ([1] * 6, [4, 1, 1], [2, 3, 1]):  # đưa vào từng cụm token
        cache, parts = None, []
        for chunk in x.split(sizes, dim=1):
            y, cache = bai.kata_10_kv_cache(chunk, qkv, out, 2, cache)
            parts.append(y)
        assert torch.allclose(torch.cat(parts, dim=1), whole)


def test_11_chuan_tung_mau():
    def loss(params, x, y):
        return ((jnp.tanh(x @ params["w"]) @ params["v"][0] - y) ** 2).sum()

    rng = np.random.default_rng(0)
    params = {"w": jnp.array(rng.normal(size=(3, 4))), "v": [jnp.array(rng.normal(size=(4, 2)))]}
    xs, ys = jnp.array(rng.normal(size=(5, 3))), jnp.array(rng.normal(size=(5, 2)))
    expected = []
    for x, y in zip(xs, ys, strict=True):
        leaves = jax.tree.leaves(jax.grad(loss)(params, x, y))
        expected.append(float(jnp.sqrt(sum((g**2).sum() for g in leaves))))
    ours = bai.kata_11_chuan_tung_mau(loss, params, xs, ys)
    assert ours.shape == (5,) and np.allclose(ours, expected, rtol=1e-4)


def test_12_rnn_scan():
    rng = np.random.default_rng(0)
    params = {"W": rng.normal(size=(4, 4)), "U": rng.normal(size=(4, 3)), "b": rng.normal(size=4)}
    params = jax.tree.map(jnp.array, params)
    xs, h, every = jnp.array(rng.normal(size=(7, 3))), jnp.zeros(4), []
    for x in xs:
        h = jnp.tanh(params["W"] @ h + params["U"] @ x + params["b"])
        every.append(h)
    last, all_h = bai.kata_12_rnn_scan(params, jnp.zeros(4), xs)
    assert np.allclose(last, h, atol=1e-5) and np.allclose(all_h, jnp.stack(every), atol=1e-5)
    jaxpr = jax.make_jaxpr(bai.kata_12_rnn_scan)(params, jnp.zeros(4), xs)
    assert "scan" in str(jaxpr) and len(jaxpr.eqns) < 7


def test_13_trung_binh_dau(caplog):
    f = bai.kata_13_trung_binh_dau
    f(np.arange(3.0), 1)  # lần đầu được phép biên dịch
    jax.config.update("jax_log_compiles", True)
    try:
        for size, n in [(4, 2), (50, 7), (128, 128), (9, 9)]:
            x = np.arange(size, dtype=float)
            assert float(f(x, n)) == pytest.approx(x[:n].mean())
    finally:
        jax.config.update("jax_log_compiles", False)
    assert not [r for r in caplog.records if "Finished XLA compilation" in r.getMessage()]


def test_14_tri_rieng_lon_nhat():
    a = np.random.default_rng(0).normal(size=(6, 6))
    a = a + a.T + 3 * np.eye(6)
    values = np.linalg.eigvalsh(a)
    top = values[np.abs(values).argmax()]
    A = jnp.array(a)
    out = bai.kata_14_tri_rieng_lon_nhat(
        lambda x: x @ A @ x / 2, jnp.ones(6), jax.random.key(0), 500
    )
    assert float(out) == pytest.approx(top, rel=1e-3)


def test_15_tich_luy():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3).double()
    x, target = rand(12, 4), torch.randint(3, (12,))
    target[[0, 1, 2, 9]] = -100  # số token thật ở các phần không đều nhau
    F.cross_entropy(model(x), target).backward()
    whole = model.weight.grad.clone()
    model.zero_grad()
    bai.kata_15_tich_luy(model, list(zip(x.split(4), target.split(4), strict=True)))
    assert torch.allclose(model.weight.grad, whole)
