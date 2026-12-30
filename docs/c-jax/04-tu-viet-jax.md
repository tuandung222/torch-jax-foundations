# C4. Tự viết JAX thu nhỏ

!!! abstract "Học xong bài này"
    - Viết được `jvp`, `vmap`, `make_jaxpr` từ đầu, dựa trên đúng một ý tưởng.
    - Giải thích được vì sao `vmap(grad(f))` hay `jit(vmap(f))` ghép được với nhau.
    - Đọc hiểu `src/mini/trace.py`, khoảng 500 dòng.

    **Cần biết trước:** bài [C2](02-trace-jaxpr.md), và JVP ở bài [A2](../a-dao-ham/02-forward-reverse.md).

    **Cách đọc:** mục 1 đến 5 theo thứ tự, vừa đọc vừa gõ. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. `jvp`, `vmap`, `jit` là ba tính năng rất khác nhau. Chúng có chung điểm gì?
    2. `vmap(f)` có chạy vòng lặp trên từng phần tử không?

## 1. Một ý tưởng duy nhất

Hàm của người dùng gọi `mul(x, y)`. Phép `mul` đó **nên làm gì**? Tùy hoàn cảnh:

| Đang ở trong | `mul(x, y)` làm |
|---|---|
| gọi bình thường | nhân hai số |
| `jvp` | nhân hai số, **và** tính đạo hàm của tích |
| `vmap` | nhân cả batch |
| `jit`, `make_jaxpr` | không nhân gì, chỉ **ghi lại** một dòng |

Vậy chỉ cần cho `mul` hỏi "hiện tại ai đang phụ trách?" rồi giao việc cho người đó. Người phụ trách gọi là **interpreter**. Đây không phải chương trình `python` chạy code hằng ngày, chỉ là một object có hàm `run`, quyết định `add` và `mul` nghĩa là gì. Mỗi tính năng của JAX là một interpreter.

Đây là đáp án câu dự đoán đầu: cùng một hàm, chạy theo nhiều **cách hiểu** khác nhau.

## 2. Khung và `jvp`

Bắt đầu với số, và hai phép cộng, nhân. Toàn bộ khung chỉ là hàm `bind`: mọi phép tính đi qua đó, và nó giao việc cho người đang phụ trách, lưu trong biến `current`. Ba thứ cần biết trước khi đọc code:

- `Dual` giữ hai số. `primal` là giá trị. `tangent` là mức nhích của giá trị đó khi input nhích, tức vector $v$ ở bài A2. Đặt tangent của `a` bằng 1 và của `b` bằng 0 nghĩa là chỉ `a` nhích.
- `use` là một khối `with` tự viết, giống `with torch.no_grad()`: vào khối thì đổi `current`, ra khối thì trả lại như cũ.
- `parent` là người phụ trách **trước khi** `JVP` vào thay. Bài này gọi đó là *tầng dưới*. Khi tính bên trong quy tắc đạo hàm, `JVP` trả quyền phụ trách về cho tầng dưới. Tầng dưới cùng là `Eval`, nơi tính ra số thật.

```python
import contextlib


class Eval:  # tầng dưới cùng: tính thật
    def run(self, op, x, y):
        return x + y if op == "add" else x * y


current = Eval()


def bind(op, x, y):  # mọi phép tính đều đi qua đây
    return current.run(op, x, y)


@contextlib.contextmanager
def use(interpreter):  # đổi người phụ trách, xong thì trả lại
    global current
    old, current = current, interpreter
    try:
        yield interpreter
    finally:
        current = old


class Tracer:
    def __add__(self, other):
        return bind("add", self, other)

    def __mul__(self, other):
        return bind("mul", self, other)


class Dual(Tracer):  # mang theo giá trị và đạo hàm
    def __init__(self, primal, tangent):
        self.primal, self.tangent = primal, tangent


class JVP:
    def __init__(self, parent):
        self.parent = parent

    def run(self, op, x, y):
        with use(self.parent):  # các phép bên trong do tầng dưới lo
            if op == "add":
                return Dual(x.primal + y.primal, x.tangent + y.tangent)
            return Dual(x.primal * y.primal, x.tangent * y.primal + x.primal * y.tangent)


def jvp(f, primals, tangents):
    with use(JVP(current)):
        out = f(*map(Dual, primals, tangents))
    return out.primal, out.tangent


print(jvp(lambda a, b: a * b + a, (2.0, 3.0), (1.0, 0.0)))
```

```text
(8.0, 4.0)
```

Đúng $8$ và $4$. Đi theo từng bước:

1. `jvp` gói `2.0` và `3.0` thành hai `Dual`, đặt `JVP` làm người phụ trách, rồi gọi hàm.
2. `a * b` gọi `Dual.__mul__`, tới `bind`, tới `JVP.run`. Giá trị là $2\times3=6$. Mức nhích theo quy tắc của tích là $1\times3+2\times0=3$. Vậy được `Dual(6, 3)`. Cộng thêm `a`, tức `Dual(2, 1)`, thì ra `Dual(8, 4)`.
3. Khi tính các phép **bên trong** quy tắc, như $1\times3$, người phụ trách đã đổi lại thành tầng dưới, ở đây là `Eval`.

Bước 3 là chỗ quan trọng nhất của bài. Nếu tầng dưới không phải `Eval` mà là một `JVP` khác, các phép bên trong quy tắc lại được lấy đạo hàm, và ta có đạo hàm bậc hai. Bản rút gọn ở trên chưa làm được điều này, vì nó chưa biết nhân một số thường với một `Dual`. Bản đầy đủ `mini.trace` thì được: mục 5 có ví dụ `grad` của `grad`.

## 3. `vmap`

`vmap(f)` biến hàm cho một mẫu thành hàm cho cả batch. Ý tưởng: đưa cho hàm một vật **khai** là một mẫu, nhưng bên trong giữ cả batch.

Từ đây dùng `mini.trace` (file `src/mini/trace.py`), có thêm mảng và nhiều phép hơn. Phần `vmap` trong đó gồm một tracer:

```text
class BatchTracer(Tracer):
    """Giữ một mảng có thêm trục batch ở đầu, nhưng khai shape của một phần tử."""
    shape = property(lambda self: np.shape(self.value)[1:])
```

và mỗi phép cần một **batching rule**: làm phép này cho cả batch thế nào? Với cộng và nhân từng phần tử thì làm y nguyên. Với tổng theo trục `k` thì đổi thành trục `k + 1`, vì trục batch đã chiếm chỗ đầu.

```python
import numpy as np

from mini import trace as mj


def f(x, y):
    print("hàm thấy shape", x.shape)
    return mj.dot(x, y)


x, y = np.arange(6.0).reshape(2, 3), np.ones((2, 3))
print(mj.vmap(f)(x, y))
print(mj.make_jaxpr(mj.vmap(mj.dot))(x, y))
```

```text
hàm thấy shape (3,)
[ 3. 12.]
{ lambda a:f64[2, 3] b:f64[2, 3] . let
    c:f64[2, 3] = mul a b
    d:f64[2] = reduce_sum[axes=(1,)] c
  in d }
```

Hàm chỉ được gọi **một lần**, và thấy shape `(3,)`. Trong jaxpr không có vòng lặp nào, chỉ là một phép nhân trên mảng `[2, 3]` rồi tổng theo trục 1. Vậy `vmap` không lặp: nó **viết lại** chương trình thành bản cho cả batch. Đó là đáp án câu dự đoán thứ hai, và là lý do `vmap` nhanh.

## 4. `make_jaxpr` và `jit`

Interpreter thứ ba không tính gì cả, chỉ ghi. Tracer của nó là `Var`: có shape, không có giá trị. Trong đoạn dưới, `prim` là phép cần làm (như `add`, `mul`), `params` là tùy chọn của phép (như `axes`), `out_shape` suy ra shape của kết quả mà không cần tính, và `Eqn` là một dòng của jaxpr:

```text
class StagingInterpreter:
    def run(self, prim, args, params):
        out = Var(self, out_shape(prim, args, params))
        self.eqns.append(Eqn(prim, list(args), params, out))
        return out
```

`jit` là phần này cộng một cache. Khóa của cache là shape của các input. `mini.trace` "biên dịch" bằng cách viết jaxpr thành mã nguồn numpy, thay cho XLA:

```python
from mini import trace as mj


def f(x):
    unused = mj.exp(x)
    return mj.sin(x) * x + 1.0


fast = mj.jit(f)
print(fast(2.0), fast(3.0), "| số bản đã biên dịch:", len(fast.cache))
print(mj.make_jaxpr(f)(2.0))
print(fast.cache[((),)][1].source)
```

```text
2.8185948536513634 1.4233600241796016 | số bản đã biên dịch: 1
{ lambda a:f64[] . let
    b:f64[] = exp a
    c:f64[] = sin a
    d:f64[] = mul c a
    e:f64[] = add d 1.0
  in e }
def program(v0):
    v1 = np.sin(v0)
    v2 = np.multiply(v1, v0)
    v3 = np.add(v2, c2)
    return v3
```

Trong dòng `print` cuối, `((),)` là khóa của cache: một input có shape `()`. Trong code sinh ra, `c2` là hằng số `1.0`, được cất riêng ngoài hàm.

`exp` có trong jaxpr nhưng không có trong bản biên dịch: phép không ai dùng đã bị bỏ. XLA làm việc này và nhiều thứ khác.

## 5. Ghép lại

Mỗi phép biến đổi nhận hàm và trả hàm, và mỗi interpreter chuyển việc cho tầng dưới nó. Vì vậy chồng lên nhau theo thứ tự nào cũng được:

```python
import jax
import jax.numpy as jnp
import numpy as np

from mini import trace as mj

x = np.array([1.0, 2.0])
mine = lambda x: mj.sin(x) * x
real = lambda x: jnp.sin(x) * x

print("grad      ", mj.grad(mine)(2.0), jax.grad(real)(2.0))
print("grad grad ", mj.grad(mj.grad(mine))(2.0), jax.grad(jax.grad(real))(2.0))
print("vmap grad ", mj.vmap(mj.grad(mine))(x), jax.vmap(jax.grad(real))(x))
print("jit vmap  ", mj.jit(mj.vmap(mine))(x), jax.jit(jax.vmap(real))(x))
```

```text
grad       0.0770037537313969 0.07700372
grad grad  -2.6508885267456486 -2.6508884
vmap grad  [1.38177329 0.07700375] [1.3817732  0.07700372]
jit vmap   [0.84147098 1.81859485] [0.84147096 1.8185948 ]
```

Hình dung `vmap(grad(f))` như một chồng ba tầng: trên cùng là đạo hàm, giữa là batch, dưới cùng là tính thật. Thứ tự này dễ nhầm, vì `vmap` viết ở **ngoài** mà lại nằm **dưới**. Lý do: `vmap` được gọi trước, nên đặt tầng batch lên trên tầng tính thật. Sau đó `grad` mới chạy và đặt tầng đạo hàm lên trên cùng.

Phép tính trong `f` luôn gặp tầng trên cùng trước. Phép `mul` trong `f` tới tầng đạo hàm. Tầng này áp quy tắc của tích, sinh ra ba phép nhân và một phép cộng. Mỗi phép đó rơi xuống tầng batch, được làm cho cả batch, rồi rơi xuống tầng tính.

`grad` cần thêm một ý nữa, là nội dung của bài [C5](05-grad.md).

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Mọi phép tính đi qua `bind`, và interpreter hiện tại quyết định phải làm gì.
    2. `jvp` mang theo đạo hàm, `vmap` giấu trục batch, `make_jaxpr` chỉ ghi lại.
    3. Mỗi interpreter dùng tầng dưới nó để làm việc. Vì vậy các phép biến đổi chồng lên nhau được.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [C5](05-grad.md).

---

## 6. Hai điểm dễ sai khi có nhiều tầng

**Lẫn đạo hàm của hai tầng.** Lấy $\frac{d}{dx}\Big[x\cdot\frac{d}{dy}(x+y)\Big]$ tại $x=1$. Đạo hàm trong bằng 1, nên cả biểu thức là $\frac{d}{dx}[x]=1$. Khi tính $x+y$, đạo hàm trong gặp hai `Dual`: $y$ là của nó, còn $x$ là của đạo hàm ngoài. Lẽ ra nó phải coi $x$ là hằng số, tức mức nhích bằng 0. Nếu không phân biệt được, nó lấy luôn mức nhích 1 của $x$, và đạo hàm trong thành $1+1=2$ thay vì 1. Lỗi này có tên là *perturbation confusion*.

Bản rút gọn ở mục 2 không phân biệt được, nên nó cho đạo hàm trong bằng 2. `mini.trace` tránh bằng cách cho mỗi tracer nhớ **chủ** của nó (`owner`), và interpreter chỉ mở tracer của chính mình. JAX dùng *tag* cho cùng mục đích.

```python
from mini import trace as mj


def outer(x):
    inner = mj.jvp(lambda y: x + y, (1.0,), (1.0,))[1]  # d/dy (x + y) = 1
    return x * inner


print(mj.jvp(outer, (1.0,), (1.0,))[1])
```

```text
1.0
```

**Biến chỉ có ở tầng ngoài.** Trong `vmap(lambda x: x * w)`, `w` không có trục batch. Interpreter batch phải trải nó ra cho đủ cỡ. JAX làm khéo hơn: đánh dấu là "không có batch" và chỉ trải ra khi quy tắc của phép đó thật sự cần.

**Đối chiếu với mã nguồn JAX** (bản 0.12.2, thư mục `jax/_src`):

| Trong `mini.trace` | Trong JAX |
|---|---|
| `bind`, interpreter hiện tại | `core.Primitive.bind`, `core.Trace` |
| `EvalInterpreter` | `core.EvalTrace` |
| `JVPInterpreter`, `DualTracer` | `interpreters/ad.py`: `JVPTrace`, `JVPTracer` |
| `BatchInterpreter`, `BatchTracer` | `interpreters/batching.py`: `BatchTrace`, `BatchTracer` |
| `StagingInterpreter`, `Var` | `interpreters/partial_eval.py`: `DynamicJaxprTrace` |
| `JVP_RULES` | các lời gọi `ad.defjvp` trong `lax/lax.py` |

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"`vmap` chạy song song trên nhiều GPU."** Không. Nó tạo một chương trình cho batch, chạy trên một thiết bị. Chia ra nhiều thiết bị là việc của sharding (bài C7).
    - **"`vmap` tiết kiệm bộ nhớ hơn vòng lặp."** Ngược lại: cả batch cùng có mặt trong bộ nhớ. `jax.lax.map` lặp từng phần tử thì chậm hơn nhưng nhẹ hơn.
    - **"PyTorch không có những thứ này."** `torch.func` có `vmap`, `grad`, `jvp`, `jacrev`, dựng trên dispatcher (bài B6).

## 8. Câu hỏi phỏng vấn

??? question "Giải thích `vmap` hoạt động thế nào."
    Nó gọi hàm một lần với tracer khai shape của một phần tử nhưng giữ cả batch. Mỗi phép tính trên tracer được đổi thành bản cho cả batch theo một batching rule. Kết quả là một chương trình không có vòng lặp. Ví dụ hay nhất: `vmap` của tích vô hướng thành phép nhân rồi tổng theo trục 1, `vmap` của nhân ma trận với vector thành nhân ma trận với ma trận.

??? question "`vmap(f, in_axes=(None, 0))` nghĩa là gì? Khi nào dùng?"
    Tham số đầu dùng chung cho cả batch, tham số thứ hai có trục batch ở vị trí 0. Trường hợp thường gặp nhất là `f(params, x)`: một bộ tham số, nhiều mẫu. Muốn chạy nhiều mô hình cùng lúc trên cùng dữ liệu thì đảo lại: `in_axes=(0, None)`.

??? question "Thêm một phép tính mới vào JAX thì phải khai báo những gì?"
    Cách tính thật, quy tắc suy ra shape (để trace), quy tắc chuyển sang StableHLO (để biên dịch), quy tắc JVP và transpose (để lấy gradient), batching rule (để `vmap`). Trong thực tế, nếu phép ghép được từ các phép có sẵn thì không phải khai báo gì. Nếu chỉ cần gradient khác thì dùng `custom_vjp`.

## 9. Bài tập

1. **(Cơ bản)** Thêm phép `sin` vào bản 40 dòng ở mục 2. Phải sửa những chỗ nào?

??? success "Lời giải"
    `bind` và `run` phải nhận số input tùy ý. `Eval` thêm `math.sin`. `JVP` thêm quy tắc `Dual(sin(x), cos(x) * dx)`, nên phải có cả `cos`. Mỗi phép mới kéo theo các phép cần cho đạo hàm của nó.

2. **(Trung bình)** Viết `jacfwd` cho `mini.trace` bằng `vmap` và `jvp`: chạy JVP cho mọi vector đơn vị cùng lúc.

??? success "Lời giải"
    ```python
    import numpy as np

    from mini import trace as mj


    def jacfwd(f):
        def jacobian(x):
            push = lambda v: mj.jvp(f, (x,), (v,))[1]
            return np.asarray(mj.vmap(push)(np.eye(len(x)))).T  # mỗi JVP cho một cột

        return jacobian


    print(jacfwd(lambda x: mj.sin(x) * x)(np.array([1.0, 2.0])))
    ```

    Ma trận đường chéo, vì mỗi output chỉ phụ thuộc input cùng vị trí.

3. **(Khó)** Viết một interpreter đếm số phép nhân của một hàm, gồm cả khi hàm đó nằm trong `grad`.

??? success "Lời giải"
    Một interpreter nhận mọi phép, tăng bộ đếm nếu là `mul`, rồi chuyển nguyên cho tầng dưới. Đặt nó ở **dưới** `grad`: `with mj.use(Counter(...)): mj.grad(f)(x)`. Nếu đặt ở trên thì chỉ đếm được các phép của `f`. Kata `kata_09_dem_phep_tinh` ở bài [E2](../e-phong-van/02-bai-code.md) có khung và test.
