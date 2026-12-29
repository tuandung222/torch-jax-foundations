"""Autograd kiểu PyTorch, viết bằng numpy: chạy tới đâu ghi đồ thị tới đó (define-by-run).

Tên gọi giữ giống PyTorch (grad_fn, next_functions, AccumulateGrad, version) để đọc xong file này
thì nhìn vào PyTorch thấy quen. Bài A3 dựng dần từng phần, bài B2 và B3 dùng lại.
"""

import contextlib
import itertools

import numpy as np

_grad_enabled = True
_sequence = itertools.count()


@contextlib.contextmanager
def set_grad_enabled(mode):
    global _grad_enabled
    old, _grad_enabled = _grad_enabled, mode
    try:
        yield
    finally:
        _grad_enabled = old


def no_grad():
    return set_grad_enabled(False)


class SavedTensor:
    """Một giá trị được giữ lại cho backward, kèm version của nó lúc được giữ."""

    def __init__(self, tensor):
        self.tensor, self.version = tensor, tensor.version

    def unpack(self):
        if self.tensor.version != self.version:
            raise RuntimeError(
                "giá trị cần cho backward đã bị sửa in-place: "
                f"đang ở version {self.tensor.version}, cần version {self.version}"
            )
        return self.tensor


class Node:
    """Một nút của đồ thị backward. ``next_functions`` trỏ về phía các input."""

    def __init__(self, name, backward, inputs, saved):
        self.name, self.backward = name, backward
        self.next_functions = [grad_edge(x) for x in inputs]
        self.saved = [SavedTensor(x) for x in saved]
        self.sequence = next(_sequence)

    def __call__(self, grad):
        if self.saved is None:
            raise RuntimeError("đồ thị đã được giải phóng sau lần backward trước")
        return self.backward(grad, *[s.unpack() for s in self.saved])

    def release(self):
        self.saved = None

    def __repr__(self):
        return f"<{self.name}Backward>"


class AccumulateGrad:
    """Nút cuối của mỗi leaf: cộng gradient vào ``.grad``."""

    name, next_functions, sequence = "AccumulateGrad", [], float("inf")

    def __init__(self, leaf):
        self.leaf = leaf

    def __call__(self, grad):
        old = self.leaf.grad
        self.leaf.grad = grad if old is None else old + grad
        return []

    def release(self):
        pass

    def __repr__(self):
        return "<AccumulateGrad>"


def grad_edge(x):
    """Gradient của ``x`` phải được gửi tới nút nào."""
    if not x.requires_grad:
        return None
    if x.grad_fn is not None:
        return x.grad_fn
    if x._accumulate is None:
        x._accumulate = AccumulateGrad(x)
    return x._accumulate


class Tensor:
    def __init__(self, data, requires_grad=False, counter=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None
        self._counter = counter or [0]  # các tensor dùng chung dữ liệu thì dùng chung bộ đếm
        self._accumulate = None

    shape = property(lambda self: self.data.shape)
    ndim = property(lambda self: self.data.ndim)
    version = property(lambda self: self._counter[0])
    is_leaf = property(lambda self: self.grad_fn is None)

    def __repr__(self):
        tail = f", grad_fn={self.grad_fn}" if self.grad_fn else ""
        return f"Tensor({self.data.round(4).tolist()}{tail})"

    def __add__(self, other):
        return add(self, other)

    def __mul__(self, other):
        return mul(self, other)

    def __matmul__(self, other):
        return matmul(self, other)

    def __pow__(self, n):
        return power(self, n)

    def __neg__(self):
        return mul(self, -1.0)

    def __sub__(self, other):
        return add(self, -wrap(other))

    def __rsub__(self, other):
        return add(other, -self)

    def __truediv__(self, other):
        return mul(self, power(wrap(other), -1.0))

    __radd__, __rmul__ = __add__, __mul__

    def sum(self, axis=None, keepdims=False):
        return sum_(self, axis, keepdims)

    def mean(self):
        return self.sum() / self.data.size

    def reshape(self, *shape):
        return reshape(self, shape)

    @property
    def T(self):
        return transpose(self)

    def detach(self):
        """Tensor mới, dùng chung dữ liệu nhưng không nối vào đồ thị."""
        return Tensor(self.data, counter=self._counter)

    def mul_(self, k):
        """Nhân in-place với một số: sửa dữ liệu, tăng version, nối thêm một nút vào đồ thị."""
        if self.requires_grad and _grad_enabled:
            if self.is_leaf:
                raise RuntimeError("không được sửa in-place một leaf đang cần gradient")
            self.grad_fn = Node("Mul", lambda g: (g * k,), [self], [])
        self.data *= k
        self._counter[0] += 1
        return self

    def backward(self, grad=None, retain_graph=False, create_graph=False):
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("chỉ tự tạo được gradient ban đầu cho output là một số")
            grad = Tensor(np.ones_like(self.data))
        run_backward(grad_edge(self), grad, retain_graph or create_graph, create_graph)


def wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def record(name, data, inputs, saved, backward, save_output=False):
    """Tạo tensor kết quả, và nếu cần thì gắn cho nó một nút backward."""
    out = Tensor(data)
    if _grad_enabled and any(x.requires_grad for x in inputs):
        out.requires_grad = True
        out.grad_fn = Node(name, backward, inputs, [out] if save_output else saved)
    return out


def run_backward(root, grad, retain_graph, create_graph):
    """Engine: một nút chỉ chạy khi đã nhận đủ gradient từ mọi nơi dùng nó."""
    if root is None:
        raise RuntimeError("tensor này không cần gradient")
    waiting, stack = {root: 0}, [root]  # đếm số cạnh đi vào mỗi nút
    while stack:
        for nxt in stack.pop().next_functions:
            if nxt is not None:
                if nxt not in waiting:
                    waiting[nxt] = 0
                    stack.append(nxt)
                waiting[nxt] += 1

    buffer, ready = {root: grad}, [root]
    with set_grad_enabled(create_graph):
        while ready:
            node = max(ready, key=lambda n: n.sequence)  # nút tạo sau chạy trước, như PyTorch
            ready.remove(node)
            grads = node(buffer.pop(node))
            if not retain_graph:
                node.release()
            for nxt, g in zip(node.next_functions, grads, strict=False):
                if nxt is None:
                    continue
                buffer[nxt] = buffer[nxt] + g if nxt in buffer else g
                waiting[nxt] -= 1
                if waiting[nxt] == 0:
                    ready.append(nxt)


def unbroadcast(grad, shape):
    """Cộng gradient dọc theo các trục đã được broadcast, để về lại ``shape``."""
    if grad.shape == tuple(shape):
        return grad
    extra = grad.ndim - len(shape)
    if extra:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=axes, keepdims=True) if axes else grad


# Mỗi phép tính: kết quả forward, thứ cần giữ lại, và hàm nhận gradient của output
# rồi trả về gradient cho từng input. Hàm đó cũng viết bằng Tensor, nên đạo hàm tiếp được.


def add(a, b):
    a, b = wrap(a), wrap(b)
    sa, sb = a.shape, b.shape
    return record(
        "Add", a.data + b.data, [a, b], [], lambda g: (unbroadcast(g, sa), unbroadcast(g, sb))
    )


def mul(a, b):
    a, b = wrap(a), wrap(b)
    return record(
        "Mul",
        a.data * b.data,
        [a, b],
        [a, b],
        lambda g, a, b: (unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)),
    )


def matmul(a, b):
    """Chỉ cho hai ma trận."""
    a, b = wrap(a), wrap(b)
    return record("Mm", a.data @ b.data, [a, b], [a, b], lambda g, a, b: (g @ b.T, a.T @ g))


def power(a, n):
    return record("Pow", a.data**n, [a], [a], lambda g, a: (g * a ** (n - 1.0) * n,))


def exp(a):  # exp, relu, tanh giữ lại output thay vì input, giống PyTorch
    return record("Exp", np.exp(a.data), [a], [], lambda g, out: (g * out,), save_output=True)


def log(a):
    return record("Log", np.log(a.data), [a], [a], lambda g, a: (g / a,))


def relu(a):
    return record(
        "Relu",
        np.maximum(a.data, 0),
        [a],
        [],
        lambda g, out: (g * Tensor(out.data > 0),),
        save_output=True,
    )


def tanh(a):
    return record(
        "Tanh", np.tanh(a.data), [a], [], lambda g, out: (g * (1.0 - out * out),), save_output=True
    )


def sum_(a, axis=None, keepdims=False):
    shape = a.shape
    kept = np.sum(a.data, axis=axis, keepdims=True).shape
    return record(
        "Sum",
        np.sum(a.data, axis=axis, keepdims=keepdims),
        [a],
        [],
        lambda g: (reshape(g, kept) * np.ones(shape),),
    )


def reshape(a, shape):
    old = a.shape
    return record("View", a.data.reshape(shape), [a], [], lambda g: (reshape(g, old),))


def transpose(a):
    return record("T", a.data.T, [a], [], lambda g: (transpose(g),))
