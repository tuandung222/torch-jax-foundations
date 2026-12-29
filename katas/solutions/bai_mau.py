"""Bài mẫu cho 15 kata. Tự làm trong ``katas/bai_lam.py`` trước khi mở file này."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import torch

from mini import trace as mj


# --8<-- [start:kata_01]
class kata_01_autograd_so:
    def __init__(self, data, parents=(), send=lambda grad: None):
        self.data, self.grad = data, 0.0
        self.parents, self.send = parents, send

    def __add__(self, other):
        def send(grad):
            self.grad += grad
            other.grad += grad

        return type(self)(self.data + other.data, (self, other), send)

    def __mul__(self, other):
        def send(grad):
            self.grad += grad * other.data
            other.grad += grad * self.data

        return type(self)(self.data * other.data, (self, other), send)

    def exp(self):
        out = math.exp(self.data)

        def send(grad):
            self.grad += grad * out

        return type(self)(out, (self,), send)

    def log(self):
        def send(grad):
            self.grad += grad / self.data

        return type(self)(math.log(self.data), (self,), send)

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:  # không đệ quy, nên đồ thị dài vẫn chạy được
            node, done = stack.pop()
            if done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in node.parents)
        self.grad = 1.0
        for node in reversed(order):
            node.send(node.grad)


# --8<-- [end:kata_01]


# --8<-- [start:kata_02]
def kata_02_unbroadcast(grad, shape):
    extra = grad.ndim - len(shape)
    grad = grad.sum(axis=tuple(range(extra)))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=stretched, keepdims=True)


# --8<-- [end:kata_02]


# --8<-- [start:kata_03]
def kata_03_cross_entropy(logits, target, ignore_index=-100):
    keep = target != ignore_index
    logits, target = logits[keep], target[keep]
    top = logits.max(dim=-1, keepdim=True).values  # trừ max để exp không tràn
    log_sum = top.squeeze(-1) + (logits - top).exp().sum(dim=-1).log()
    chosen = logits.gather(-1, target[:, None]).squeeze(-1)
    return (log_sum - chosen).mean()


# --8<-- [end:kata_03]


# --8<-- [start:kata_04]
def kata_04_layer_norm(x, weight, bias, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps) * weight + bias


# --8<-- [end:kata_04]


# --8<-- [start:kata_05]
def kata_05_attention(x, qkv, out, heads):
    B, T, dim = x.shape
    q, k, v = (x @ qkv).chunk(3, dim=-1)
    q, k, v = (t.view(B, T, heads, -1).transpose(1, 2) for t in (q, k, v))
    scores = q @ k.transpose(-2, -1) / math.sqrt(dim // heads)
    future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return (weights @ v).transpose(1, 2).reshape(B, T, dim) @ out


# --8<-- [end:kata_05]


# --8<-- [start:kata_06]
class kata_06_adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.t = [0] * len(self.params)  # mỗi tham số đếm bước riêng
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        for i, (p, m, v) in enumerate(zip(self.params, self.m, self.v, strict=True)):
            if p.grad is None:
                continue
            self.t[i] += 1
            p.mul_(1 - self.lr * self.weight_decay)
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            m_hat, v_hat = m / (1 - b1 ** self.t[i]), v / (1 - b2 ** self.t[i])
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

    def zero_grad(self):
        for p in self.params:
            p.grad = None


# --8<-- [end:kata_06]


# --8<-- [start:kata_07]
class kata_07_linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(x, w)
        return x @ w + b

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        return (
            grad @ w.T if need_x else None,
            x.T @ grad if need_w else None,
            grad.sum(dim=0) if need_b else None,
        )


# --8<-- [end:kata_07]


# --8<-- [start:kata_08]
class _Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run, x):
        ctx.run, ctx.rng = run, torch.get_rng_state()
        ctx.save_for_backward(x)
        with torch.no_grad():
            return run(x)

    @staticmethod
    def backward(ctx, grad):
        x = ctx.saved_tensors[0].detach().requires_grad_()
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.set_rng_state(ctx.rng)  # để Dropout rút lại đúng mask cũ
            out = ctx.run(x)
        out.backward(grad)
        return None, x.grad


def kata_08_checkpoint(run, x):
    return _Checkpoint.apply(run, x)


# --8<-- [end:kata_08]


# --8<-- [start:kata_09]
def kata_09_dem_phep_tinh(f, *args):
    class Counter:
        def __init__(self, parent):
            self.parent, self.counts = parent, {}

        def run(self, prim, args, params):
            self.counts[prim.name] = self.counts.get(prim.name, 0) + 1
            with mj.use(self.parent):
                return mj.bind(prim, *args, **params)

    with mj.use(Counter(mj._current)) as counter:
        f(*args)
    return counter.counts


# --8<-- [end:kata_09]


# --8<-- [start:kata_10]
def kata_10_kv_cache(x, qkv, out, heads, cache=None):
    B, T, dim = x.shape
    q, k, v = (x @ qkv).chunk(3, dim=-1)
    q, k, v = (t.view(B, T, heads, -1).transpose(1, 2) for t in (q, k, v))
    if cache is not None:
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    total = k.shape[2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(dim // heads)
    # hàng i là token thứ (total - T + i), được nhìn các cột 0..total - T + i
    future = torch.ones(T, total, dtype=torch.bool, device=x.device).triu(total - T + 1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return (weights @ v).transpose(1, 2).reshape(B, T, dim) @ out, (k, v)


# --8<-- [end:kata_10]


# --8<-- [start:kata_11]
def kata_11_chuan_tung_mau(loss, params, xs, ys):
    grads = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))(params, xs, ys)
    squares = [(g.reshape(len(g), -1) ** 2).sum(axis=1) for g in jax.tree.leaves(grads)]
    return jnp.sqrt(sum(squares))


# --8<-- [end:kata_11]


# --8<-- [start:kata_12]
def kata_12_rnn_scan(params, h0, xs):
    def step(h, x):
        h = jnp.tanh(params["W"] @ h + params["U"] @ x + params["b"])
        return h, h

    return jax.lax.scan(step, h0, xs)


# --8<-- [end:kata_12]


# --8<-- [start:kata_13]
@jax.jit
def _masked_mean(x, n):
    inside = jnp.arange(len(x)) < n
    return jnp.where(inside, x, 0.0).sum() / n


def kata_13_trung_binh_dau(x, n, max_len=128):
    x = np.asarray(x, dtype=np.float32)
    return _masked_mean(jnp.asarray(np.pad(x, (0, max_len - len(x)))), n)


# --8<-- [end:kata_13]


# --8<-- [start:kata_14]
def kata_14_tri_rieng_lon_nhat(f, x, key, steps=100):
    def hvp(v):
        return jax.jvp(jax.grad(f), (x,), (v,))[1]

    def step(v, _):
        v = hvp(v)
        return v / jnp.linalg.norm(v), None

    v = jax.random.normal(key, x.shape)
    v, _ = jax.lax.scan(step, v / jnp.linalg.norm(v), None, length=steps)
    return v @ hvp(v)


# --8<-- [end:kata_14]


# --8<-- [start:kata_15]
def kata_15_tich_luy(model, chunks, ignore_index=-100):
    total = sum((target != ignore_index).sum() for _, target in chunks)
    model.zero_grad()
    for x, target in chunks:
        loss = torch.nn.functional.cross_entropy(
            model(x), target, ignore_index=ignore_index, reduction="sum"
        )
        (loss / total).backward()


# --8<-- [end:kata_15]
