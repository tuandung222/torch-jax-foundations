"""Hai engine tự viết phải cho cùng gradient với PyTorch, JAX và sai phân số."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from mini import tape, trace

RNG = np.random.default_rng(0)


def test_tape_giong_torch_tren_mlp():
    x, w1, b1, w2 = (RNG.normal(size=s) for s in [(5, 3), (3, 4), (4,), (4, 2)])

    def net(lib, relu, x, w1, b1, w2):
        h = relu(x @ w1 + b1)
        out = lib.tanh(h @ w2)
        return ((out - 0.5) ** 2.0).mean() + lib.exp(out).sum(1).mean()

    mine = [tape.Tensor(v, requires_grad=True) for v in (x, w1, b1, w2)]
    real = [torch.tensor(v, requires_grad=True) for v in (x, w1, b1, w2)]
    a, b = net(tape, tape.relu, *mine), net(torch, torch.relu, *real)
    a.backward()
    b.backward()
    assert a.data == pytest.approx(b.item())
    for p, q in zip(mine, real, strict=True):
        np.testing.assert_allclose(p.grad.data, q.grad.numpy(), atol=1e-12)


def test_tape_dao_ham_bac_hai():
    x = tape.Tensor(3.0, requires_grad=True)
    (x**3.0).backward(create_graph=True)
    first, x.grad = x.grad, None
    assert first.data == 27
    first.backward()
    assert x.grad.data == 18


def test_tape_loi_giong_torch():
    x = tape.Tensor([1.0, 2.0], requires_grad=True)
    y = tape.exp(x)
    loss = y.sum()
    loss.backward()
    with pytest.raises(RuntimeError, match="giải phóng"):
        loss.backward()
    y = tape.exp(x)
    y.mul_(2.0)
    with pytest.raises(RuntimeError, match="in-place"):
        y.sum().backward()
    y = tape.exp(x)
    y.detach().mul_(2.0)  # sửa qua một tensor khác dùng chung dữ liệu cũng bị phát hiện
    with pytest.raises(RuntimeError, match="in-place"):
        y.sum().backward()
    with pytest.raises(RuntimeError, match="leaf"):
        x.mul_(2.0)
    x.grad = None
    y = x + 0.0
    y.mul_(5.0)  # phép cộng không cần giữ lại y nên sửa được
    y.sum().backward()
    assert x.grad.data.tolist() == [5, 5]


def test_tape_thu_tu_chay_khi_co_nhanh():
    x = tape.Tensor(2.0, requires_grad=True)
    a = x * 3.0
    (a * a + a).backward()  # 9x^2 + 3x
    assert x.grad.data == 18 * 2 + 3


def f(lib, x, y):
    return lib.sin(x) * y + lib.exp(x * y) + lib.log(y) * lib.cos(x)


@pytest.mark.parametrize("arg", [0, 1])
def test_trace_giong_jax(arg):
    jax.config.update("jax_enable_x64", True)
    try:
        real = jax.grad(lambda x, y: f(jnp, x, y), argnums=arg)(0.3, 1.7)
    finally:
        jax.config.update("jax_enable_x64", False)
    g = (lambda x: f(trace, x, 1.7)) if arg == 0 else (lambda y: f(trace, 0.3, y))
    point = (0.3, 1.7)[arg]
    assert trace.grad(g)(point) == pytest.approx(float(real))
    assert trace.jvp(g, (point,), (1.0,))[1] == pytest.approx(float(real))


def test_trace_ket_hop_cac_phep_bien_doi():
    X, y, w = RNG.normal(size=(6, 3)), RNG.normal(size=6), RNG.normal(size=3)

    def loss(w, x, y):
        e = trace.dot(w, x) - y
        return e * e

    want = 2 * (X @ w - y)[:, None] * X
    per_sample = trace.vmap(trace.grad(loss), in_axes=(None, 0, 0))
    np.testing.assert_allclose(per_sample(w, X, y), want)
    np.testing.assert_allclose(trace.jit(per_sample)(w, X, y), want)
    np.testing.assert_allclose(trace.vmap(trace.jit(trace.grad(loss)), (None, 0, 0))(w, X, y), want)

    def total(w):
        return trace.reduce_sum(trace.vmap(loss, in_axes=(None, 0, 0))(w, X, y))

    np.testing.assert_allclose(trace.grad(total)(w), want.sum(0))
    v = RNG.normal(size=3)
    hvp = trace.jvp(trace.grad(total), (w,), (v,))[1]
    np.testing.assert_allclose(hvp, 2 * X.T @ (X @ v))


def test_trace_dao_ham_bac_cao():
    d = trace.sin
    for want in (np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x)):
        d = trace.grad(d)
        assert d(0.7) == pytest.approx(want(0.7))


def test_trace_re_nhanh_theo_gia_tri():
    def absolute(x):
        return x if x > 0 else -x

    assert trace.grad(absolute)(-2.0) == -1  # grad giữ giá trị thật nên if chạy được
    with pytest.raises(TypeError, match="không có giá trị"):
        trace.jit(absolute)(-2.0)


def test_jit_trace_mot_lan_cho_moi_shape():
    count = []
    g = trace.jit(lambda x: count.append(1) or trace.reduce_sum(x * x))
    for v in (np.ones(3), np.zeros(3), np.ones(4)):
        g(v)
    assert len(count) == 2
