"""JAX thu nhỏ: một hàm Python, nhiều cách chạy nó.

Mọi phép tính đi qua ``bind``. ``bind`` hỏi interpreter hiện tại phải làm gì: tính ra số, tính kèm
đạo hàm, tính cả batch, hay chỉ ghi lại thành jaxpr. Bài C4 dựng ba cái đầu, bài C5 dựng ``grad``.
"""

import contextlib
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- phép tính cơ bản


class Primitive:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


add_p, mul_p, neg_p = Primitive("add"), Primitive("mul"), Primitive("neg")
sin_p, cos_p, exp_p, log_p = map(Primitive, ("sin", "cos", "exp", "log"))
sum_p, broadcast_p = Primitive("reduce_sum"), Primitive("broadcast")


def broadcast_impl(x, shape, axes):
    kept = [1 if i in axes else n for i, n in enumerate(shape)]
    return np.broadcast_to(np.reshape(x, kept), shape)


IMPL = {
    add_p: np.add,
    mul_p: np.multiply,
    neg_p: np.negative,
    sin_p: np.sin,
    cos_p: np.cos,
    exp_p: np.exp,
    log_p: np.log,
    sum_p: lambda x, axes: np.sum(x, axis=axes),
    broadcast_p: broadcast_impl,
}


def bind(prim, *args, **params):
    return _current.run(prim, args, params)


def same_shape(x, y):
    """Như ``jax.lax``: hai vế của add và mul phải cùng shape, số thì được trải ra."""
    sx, sy = np.shape(x), np.shape(y)
    if sx == sy:
        return x, y
    if sx == ():
        return broadcast(x, sy), y
    if sy == ():
        return x, broadcast(y, sx)
    raise TypeError(f"shape khác nhau: {sx} và {sy}")


def add(x, y):
    return bind(add_p, *same_shape(x, y))


def mul(x, y):
    return bind(mul_p, *same_shape(x, y))


def neg(x):
    return bind(neg_p, x)


def sin(x):
    return bind(sin_p, x)


def cos(x):
    return bind(cos_p, x)


def exp(x):
    return bind(exp_p, x)


def log(x):
    return bind(log_p, x)


def reduce_sum(x, axes=None):
    return bind(sum_p, x, axes=tuple(range(np.ndim(x))) if axes is None else axes)


def broadcast(x, shape, axes=None):
    """``axes`` là các trục mới của kết quả."""
    return bind(
        broadcast_p, x, shape=shape, axes=tuple(range(len(shape))) if axes is None else axes
    )


def dot(x, y):
    return reduce_sum(mul(x, y))


# ---------------------------------------------------------------- interpreter và tracer


class EvalInterpreter:
    """Tầng dưới cùng: tính ra số thật bằng numpy."""

    def run(self, prim, args, params):
        return IMPL[prim](*args, **params)


_current = EvalInterpreter()


@contextlib.contextmanager
def use(interpreter):
    global _current
    old, _current = _current, interpreter
    try:
        yield interpreter
    finally:
        _current = old


class Tracer:
    """Vật thay cho mảng khi hàm của người dùng đang được trace."""

    ndim = property(lambda self: len(self.shape))

    def __add__(self, other):
        return add(self, other)

    def __mul__(self, other):
        return mul(self, other)

    def __neg__(self):
        return neg(self)

    def __sub__(self, other):
        return add(self, neg(other))

    def __rsub__(self, other):
        return add(other, neg(self))

    __radd__, __rmul__ = __add__, __mul__
    __array_ufunc__ = None  # để numpy nhường các toán tử +, * cho Tracer

    def __gt__(self, other):
        return self.concrete() > other

    def concrete(self):
        raise TypeError(f"{type(self).__name__} chỉ có shape {self.shape}, không có giá trị")


# ---------------------------------------------------------------- jvp


class DualTracer(Tracer):
    def __init__(self, owner, primal, tangent):
        self.owner, self.primal, self.tangent = owner, primal, tangent

    shape = property(lambda self: np.shape(self.primal))

    def concrete(self):
        return self.primal.concrete() if isinstance(self.primal, Tracer) else self.primal


class JVPInterpreter:
    """Tính giá trị và đạo hàm theo một hướng cùng lúc."""

    def __init__(self, parent):
        self.parent = parent

    def run(self, prim, args, params):
        mine = [isinstance(a, DualTracer) and a.owner is self for a in args]
        primals = [a.primal if m else a for a, m in zip(args, mine, strict=True)]
        tangents = [a.tangent if m else None for a, m in zip(args, mine, strict=True)]
        with use(self.parent):
            if all(t is None for t in tangents):
                return bind(prim, *primals, **params)
            return DualTracer(self, *JVP_RULES[prim](primals, tangents, **params))


def plus(a, b):
    """Cộng hai tangent, trong đó ``None`` nghĩa là 0."""
    return b if a is None else a if b is None else add(a, b)


def jvp_mul(primals, tangents):
    (x, y), (dx, dy) = primals, tangents
    left = None if dx is None else mul(dx, y)
    right = None if dy is None else mul(x, dy)
    return mul(x, y), plus(left, right)


def jvp_sin(primals, tangents):
    return sin(*primals), mul(cos(*primals), *tangents)


def jvp_cos(primals, tangents):
    return cos(*primals), mul(neg(sin(*primals)), *tangents)


def jvp_exp(primals, tangents):
    out = exp(*primals)
    return out, mul(out, *tangents)


def jvp_log(primals, tangents):
    out = log(*primals)
    return out, mul(exp(neg(out)), *tangents)  # 1/x viết thành exp(-log x)


JVP_RULES = {
    add_p: lambda p, t: (add(*p), plus(*t)),
    mul_p: jvp_mul,
    neg_p: lambda p, t: (neg(*p), neg(*t)),
    sin_p: jvp_sin,
    cos_p: jvp_cos,
    exp_p: jvp_exp,
    log_p: jvp_log,
    sum_p: lambda p, t, axes: (reduce_sum(*p, axes), reduce_sum(*t, axes)),
    broadcast_p: lambda p, t, shape, axes: (
        broadcast(*p, shape, axes),
        broadcast(*t, shape, axes),
    ),
}


def jvp(f, primals, tangents):
    with use(JVPInterpreter(_current)) as me:
        out = f(*[DualTracer(me, p, t) for p, t in zip(primals, tangents, strict=True)])
    if isinstance(out, DualTracer) and out.owner is me:
        return out.primal, out.tangent
    return out, np.zeros(np.shape(out))


# ---------------------------------------------------------------- vmap


class BatchTracer(Tracer):
    """Giữ một mảng có thêm trục batch ở đầu, nhưng khai shape của một phần tử."""

    def __init__(self, owner, value):
        self.owner, self.value = owner, value

    shape = property(lambda self: np.shape(self.value)[1:])


class BatchInterpreter:
    def __init__(self, parent, size):
        self.parent, self.size = parent, size

    def run(self, prim, args, params):
        mine = [isinstance(a, BatchTracer) and a.owner is self for a in args]
        with use(self.parent):
            if not any(mine):
                return bind(prim, *args, **params)
            values = [
                a.value if m else broadcast(a, (self.size, *np.shape(a)), (0,))
                for a, m in zip(args, mine, strict=True)
            ]
            if "axes" in params:  # trục batch đứng đầu, nên các trục khác lùi lại một
                params = {**params, "axes": tuple(a + 1 for a in params["axes"])}
            if "shape" in params:
                params = {**params, "shape": (self.size, *params["shape"])}
            return BatchTracer(self, bind(prim, *values, **params))


def vmap(f, in_axes=None):
    def batched(*args):
        flags = in_axes or (0,) * len(args)
        size = next(np.shape(a)[0] for a, axis in zip(args, flags, strict=True) if axis == 0)
        with use(BatchInterpreter(_current, size)) as me:
            wrapped = [
                BatchTracer(me, a) if axis == 0 else a for a, axis in zip(args, flags, strict=True)
            ]
            out = f(*wrapped)
        if isinstance(out, BatchTracer) and out.owner is me:
            return out.value
        return broadcast(out, (size, *np.shape(out)), (0,))

    return batched


# ---------------------------------------------------------------- jaxpr


class Var(Tracer):
    """Một biến trong jaxpr: có shape, không có giá trị."""

    def __init__(self, owner, shape):
        self.owner, self.shape = owner, shape


@dataclass
class Eqn:
    prim: Primitive
    inputs: list
    params: dict
    out: Var


@dataclass
class Jaxpr:
    inputs: list
    eqns: list = field(default_factory=list)
    out: object = None

    def __str__(self):
        names = {}

        def show(x, declare=False):
            if not isinstance(x, Var):
                return f"{np.round(x, 4)}" if np.ndim(x) == 0 else f"const{list(np.shape(x))}"
            if x not in names:
                names[x] = "abcdefghijklmnopqrstuvwxyz"[len(names)]
            return f"{names[x]}:f64{list(x.shape)}" if declare else names[x]

        lines = [f"{{ lambda {' '.join(show(v, True) for v in self.inputs)} . let"]
        for e in self.eqns:
            args = " ".join(show(x) for x in e.inputs)
            params = "".join(f" {k}={v}" for k, v in e.params.items())
            lines.append(f"    {show(e.out, True)} = {e.prim}{params and f'[{params[1:]}]'} {args}")
        return "\n".join([*lines, f"  in {show(self.out)} }}"])


def out_shape(prim, args, params):
    """Shape của kết quả, suy ra mà không cần tính."""
    if prim is broadcast_p:
        return params["shape"]
    shape = np.shape(args[0])
    if prim is sum_p:
        return tuple(n for i, n in enumerate(shape) if i not in params["axes"])
    return shape


def write_down(interpreter, prim, args, params):
    out = Var(interpreter, out_shape(prim, args, params))
    interpreter.eqns.append(Eqn(prim, list(args), params, out))
    return out


class StagingInterpreter:
    """Không tính gì cả, chỉ ghi lại từng phép tính thành một dòng của jaxpr."""

    def __init__(self):
        self.eqns = []

    def new_input(self, shape):
        return Var(self, shape)

    def run(self, prim, args, params):
        return write_down(self, prim, args, params)


def make_jaxpr(f):
    def build(*args):
        with use(StagingInterpreter()) as me:
            inputs = [me.new_input(np.shape(a)) for a in args]
            out = f(*inputs)
        return Jaxpr(inputs, me.eqns, out)

    return build


def eval_jaxpr(jaxpr, args):
    """Chạy lại jaxpr bằng interpreter hiện tại, nên jaxpr cũng đạo hàm và vmap được."""
    env = dict(zip(jaxpr.inputs, args, strict=True))

    def read(x):
        return env.get(x, x) if isinstance(x, Var) else x

    for e in jaxpr.eqns:
        env[e.out] = bind(e.prim, *map(read, e.inputs), **e.params)
    return read(jaxpr.out)


# ---------------------------------------------------------------- jit


def jit(f):
    """Trace một lần cho mỗi bộ shape, rồi dùng lại bản đã "biên dịch"."""
    cache = {}

    def wrapped(*args):
        key = tuple(np.shape(a) for a in args)
        if key not in cache:
            jaxpr = make_jaxpr(f)(*args)
            cache[key] = jaxpr, compile_jaxpr(jaxpr)
        jaxpr, program = cache[key]
        if isinstance(_current, EvalInterpreter):
            return program(*args)
        return eval_jaxpr(jaxpr, args)  # đang ở trong grad, vmap...: để tầng đó xử lý

    wrapped.cache = cache
    return wrapped


def dead_code_elimination(jaxpr):
    """Bỏ các dòng mà kết quả không ai dùng."""
    needed, kept = {jaxpr.out} if isinstance(jaxpr.out, Var) else set(), []
    for e in reversed(jaxpr.eqns):
        if e.out in needed:
            kept.append(e)
            needed |= {x for x in e.inputs if isinstance(x, Var)}
    return Jaxpr(jaxpr.inputs, kept[::-1], jaxpr.out)


def compile_jaxpr(jaxpr):
    """Dịch jaxpr thành một hàm Python không còn tracer. Trong JAX, việc này do XLA làm."""
    names, scope = {}, {"np": np, "broadcast": broadcast_impl}

    def name(x):
        if isinstance(x, Var):
            return names.setdefault(x, f"v{len(names)}")
        scope[f"c{len(scope)}"] = x
        return f"c{len(scope) - 1}"

    def call(e):
        args = ", ".join(map(name, e.inputs))
        if e.prim is sum_p:
            return f"np.sum({args}, axis={e.params['axes']})"
        if e.prim is broadcast_p:
            return f"broadcast({args}, {e.params['shape']}, {e.params['axes']})"
        return f"np.{IMPL[e.prim].__name__}({args})"

    lines = [f"def program({', '.join(map(name, jaxpr.inputs))}):"]
    lines += [f"    {name(e.out)} = {call(e)}" for e in dead_code_elimination(jaxpr).eqns]
    lines += [f"    return {name(jaxpr.out)}"]
    exec("\n".join(lines), scope)
    scope["program"].source = "\n".join(lines)
    return scope["program"]


# ---------------------------------------------------------------- grad


class PartialInterpreter:
    """Biết giá trị thì tính ngay, chưa biết thì ghi lại.

    Khi lấy đạo hàm tại một điểm, giá trị của hàm thì biết, còn tangent thì chưa. Phần được ghi
    lại vì vậy chỉ gồm các phép tính trên tangent, và luôn là một chương trình tuyến tính.
    """

    def __init__(self, parent):
        self.parent, self.eqns = parent, []

    def run(self, prim, args, params):
        if any(isinstance(a, Var) and a.owner is self for a in args):
            return write_down(self, prim, args, params)
        with use(self.parent):
            return bind(prim, *args, **params)


def linearize(f, *primals):
    """Trả về ``f(*primals)`` và chương trình tuyến tính tangent -> tangent dưới dạng jaxpr."""
    with use(PartialInterpreter(_current)) as me:
        tangents = [Var(me, np.shape(p)) for p in primals]
        out, tangent = jvp(f, primals, tangents)
    return out, Jaxpr(tangents, me.eqns, tangent)


def transpose(linear, cotangent):
    """Chạy ngược chương trình tuyến tính: từ cotangent của output ra cotangent của các input."""
    ct = {linear.out: cotangent} if isinstance(linear.out, Var) else {}

    def is_linear(x):
        return isinstance(x, Var) and x.owner is e.out.owner

    def send(x, value):
        ct[x] = value if x not in ct else add(ct[x], value)

    for e in reversed(linear.eqns):
        if e.out not in ct:
            continue
        g, x = ct.pop(e.out), e.inputs[0]
        if e.prim is add_p:
            for x in filter(is_linear, e.inputs):
                send(x, g)
        elif e.prim is neg_p:
            send(x, neg(g))
        elif e.prim is mul_p:  # đúng một vế là tangent, vế kia là số đã biết
            x, known = e.inputs if is_linear(x) else e.inputs[::-1]
            send(x, mul(g, known))
        elif e.prim is sum_p:
            send(x, broadcast(g, x.shape, e.params["axes"]))
        elif e.prim is broadcast_p:
            send(x, reduce_sum(g, e.params["axes"]))
        else:
            raise TypeError(f"{e.prim} không phải phép tuyến tính")
    return [ct.get(v, np.zeros(v.shape)) for v in linear.inputs]


def vjp(f, *primals):
    out, linear = linearize(f, *primals)
    return out, lambda cotangent: transpose(linear, cotangent)


def value_and_grad(f):
    def wrapped(x, *rest):
        out, pull = vjp(lambda x: f(x, *rest), x)
        if np.shape(out) != ():
            raise TypeError(
                f"grad chỉ dùng cho hàm trả về một số, ở đây output có shape {np.shape(out)}"
            )
        return out, pull(1.0)[0]

    return wrapped


def grad(f):
    return lambda *args: value_and_grad(f)(*args)[1]
