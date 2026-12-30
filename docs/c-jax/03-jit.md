# C3. `jit`, XLA, vòng lặp và rẽ nhánh

!!! abstract "Học xong bài này"
    - Đoán được một lần gọi có gây biên dịch lại không.
    - Chọn đúng giữa `static_argnums`, `lax.cond`, `lax.scan`.
    - Đo thời gian JAX cho đúng.

    **Cần biết trước:** bài [C2](02-trace-jaxpr.md).

    **Cách đọc:** mục 1 đến 4 là phần chính. Mục 5 và 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. `f` đã `jit`. Gọi `f(2.0)`, `f(3.0)`, `f(2)`. Trace mấy lần?
    2. Vòng `for` Python 1000 bước trong `jit` có gì không ổn, dù kết quả đúng?

## 1. Chuyện gì xảy ra ở lần gọi đầu

![Từ hàm Python tới kernel: trace, jaxpr, StableHLO, XLA](../assets/c3-jit.svg)

1. **Trace** hàm với tracer, được jaxpr (bài C2).
2. **Chuyển sang StableHLO** (*lowering*), một dạng đồ thị chung cho nhiều thư viện.
3. **XLA biên dịch:** gộp phép tính, bỏ phép thừa, sắp xếp bộ nhớ, sinh code cho CPU, GPU hoặc TPU.
4. **Cất** bản đã biên dịch vào cache, rồi chạy.

Từ lần thứ hai, nếu tra cache thấy thì nhảy thẳng tới bước chạy, không động tới thân hàm Python nữa. (*Cache* ở đây là một từ điển: khóa là mô tả của input, giá trị là chương trình đã biên dịch.)

XLA thay đổi chương trình khá nhiều. Hàm dưới có năm phép: `exp`, `sin`, nhân 2, `sin` lần nữa, cộng. Trong đó `sin` bị tính hai lần, còn kết quả của `exp` thì không ai dùng.

Để xem XLA làm gì với hàm này, đoạn code gọi riêng từng bước ở trên. `.lower(1.0)` là bước 1 và 2, `.compile()` là bước 3, `.as_text()` lấy chương trình đã biên dịch ra dạng chữ:

```python
import jax
import jax.numpy as jnp


def f(x):
    unused = jnp.exp(x)
    return jnp.sin(x) * 2 + jnp.sin(x)


print("số phép trong jaxpr:", len(jax.make_jaxpr(f)(1.0).eqns))
compiled = jax.jit(f).lower(1.0).compile().as_text()
print(
    "sau XLA: sin xuất hiện",
    compiled.count("sine("),
    "lần, exp",
    compiled.count("exponential("),
    "lần",
)
```

```text
số phép trong jaxpr: 5
sau XLA: sin xuất hiện 1 lần, exp 0 lần
```

## 2. Khóa của cache

Khóa gồm: **shape và kiểu số** của từng leaf, **cấu trúc** của pytree, **giá trị** của các tham số static, và **chính hàm đó**. Khác một thứ là phải biên dịch lại. Hai thứ ít gặp hơn cũng nằm trong khóa: `weak_type` (số Python `2.0` khác với `jnp.float32(2.0)`), và cách mảng được chia lên các thiết bị (*sharding*, bài [C7](07-huan-luyen.md)).

```python
import jax
import jax.numpy as jnp

traces = 0


@jax.jit
def f(x):
    global traces
    traces += 1  # side effect, nên chỉ chạy lúc trace
    return x * 2


for label, x in [
    ("2.0", 2.0),
    ("3.0", 3.0),
    ("2 (int)", 2),
    ("mảng cỡ 3", jnp.ones(3)),
    ("mảng cỡ 3 khác", jnp.zeros(3)),
    ("mảng cỡ 4", jnp.ones(4)),
    ("cỡ 3, int32", jnp.ones(3, dtype=jnp.int32)),
]:
    f(x)
    print(f"{label:16} tổng số lần trace: {traces}")
```

```text
2.0              tổng số lần trace: 1
3.0              tổng số lần trace: 1
2 (int)          tổng số lần trace: 2
mảng cỡ 3        tổng số lần trace: 3
mảng cỡ 3 khác   tổng số lần trace: 3
mảng cỡ 4        tổng số lần trace: 4
cỡ 3, int32      tổng số lần trace: 5
```

Đáp án câu dự đoán đầu: **hai** lần. `2.0` và `3.0` cùng kiểu nên dùng chung, `2` là int nên phải trace lại. Mẹo đếm bằng biến toàn cục ở trên rất tiện để dò lỗi.

`torch.compile` có thể tự tạo một bản dùng chung cho nhiều cỡ (bài [B7](../b-torch/07-torch-compile.md)). JAX thì không: **mỗi shape mới là một lần biên dịch**. Với câu có độ dài thay đổi, cách thường dùng là chọn vài mức cố định, chẳng hạn 128, 256, 512, rồi thêm padding cho mỗi câu dài tới mức gần nhất. Cách này gọi là *bucketing*.

**Ba cách vô tình biên dịch lại:**

- `jax.jit(lambda x: ...)` đặt trong vòng lặp. Mỗi vòng tạo một hàm **mới**, nên cache luôn trống. Đưa `jit` ra ngoài.
- Tham số static có giá trị mới liên tục. Ví dụ: cho số thứ tự của bước huấn luyện làm static thì bước nào cũng phải biên dịch.
- Batch cuối của epoch bị lẻ: thêm một lần biên dịch cho cỡ đó. Nếu cỡ thay đổi liên tục thì lần nào cũng biên dịch. Bỏ batch lẻ hoặc đệm cho đủ.

## 3. `static_argnums`

Muốn dùng một tham số trong `range`, trong `if`, hay làm shape thì cho nó thành static: giá trị được biết lúc trace, đổi lại mỗi giá trị mới là một lần biên dịch. Chỉ ra tham số static bằng vị trí (`static_argnums=1`) hoặc bằng tên (`static_argnames="n"`). Ở đoạn dưới, dòng `@partial(jax.jit, static_argnames="n")` tương đương với viết `power = jax.jit(power, static_argnames="n")` sau khi định nghĩa `power`.

```python
from functools import partial

import jax


@partial(jax.jit, static_argnames="n")
def power(x, n):
    print("trace với n =", n)
    out = 1.0
    for _ in range(n):
        out = out * x
    return out


print(power(2.0, 3), power(5.0, 3), power(2.0, 4))
```

```text
trace với n = 3
trace với n = 4
8.0 125.0 16.0
```

Gọi ba lần nhưng chỉ trace hai lần: `power(5.0, 3)` dùng lại bản đã biên dịch cho `n = 3`. Vòng `for` chạy được vì `n` là số thật lúc trace, không phải tracer.

Dùng static cho thứ có **ít giá trị khác nhau**: số lớp, tên hàm kích hoạt, cờ `train`. Giá trị phải **hash được**, tức dùng làm khóa của dict được: số, chuỗi, tuple thì được, list và mảng thì không.

## 4. Vòng lặp và rẽ nhánh bên trong `jit`

Vòng `for` Python bị trải ra lúc trace. 1000 bước thì jaxpr dài 1000 lần, trace và biên dịch rất lâu. Đó là đáp án câu dự đoán thứ hai. `jax.lax.scan` ghi vòng lặp thành **một** phép.

Cú pháp là `jax.lax.scan(body, init, xs)`:

- `body` là thân vòng lặp. Nó nhận trạng thái hiện tại và một phần tử của `xs`, trả về trạng thái mới và output của bước đó.
- `init` là trạng thái ban đầu, `xs` là dãy cần đi qua.
- Kết quả gồm trạng thái cuối, và output của mọi bước xếp thành một mảng.

Ví dụ: cộng dồn dãy $(1,2,3)$, giống `cumsum` của pandas. Trạng thái bắt đầu từ 0, lần lượt thành 1, 3, 6. Output của mỗi bước chính là trạng thái mới:

```python
import jax
import jax.numpy as jnp


def body(carry, x):  # carry: trạng thái, x: phần tử của bước này
    new = carry + x
    return new, new  # (trạng thái mới, output của bước này)


final, outputs = jax.lax.scan(body, 0, jnp.array([1, 2, 3]))
print("trạng thái cuối:", final, "| output từng bước:", outputs)
```

```text
trạng thái cuối: 6 | output từng bước: [1 3 6]
```

Bây giờ so với vòng `for` trên 50 bước. Lần này không có dãy input nào, chỉ có số bước, và cũng không cần ghi output:

```python
import jax
import jax.numpy as jnp


def unrolled(x):
    for _ in range(50):
        x = jnp.sin(x)
    return x


def scanned(x):
    def body(carry, _):
        return jnp.sin(carry), None

    final, _ = jax.lax.scan(body, x, None, length=50)
    return final


print(
    "số dòng jaxpr:",
    len(jax.make_jaxpr(unrolled)(1.0).eqns),
    "so với",
    len(jax.make_jaxpr(scanned)(1.0).eqns),
)
print("kết quả gần bằng:", jnp.allclose(unrolled(1.0), scanned(1.0)))
print(jax.make_jaxpr(scanned)(1.0))
```

```text
số dòng jaxpr: 50 so với 1
kết quả gần bằng: True
{ lambda ; a:f32[]. let
    b:f32[] = scan[
      ft_in=((), (None,), ())
      ft_out=((None,), ())
      jaxpr={ lambda ; c:f32[]. let d:f32[] = sin c in (d,) }
      length=50
      reverse=False
      unroll=1
    ] a
  in (b,) }
```

Trong jaxpr chỉ cần nhìn hai chỗ: `length=50` là số bước, `jaxpr={...}` là thân vòng lặp, có đúng một dòng `sin`. Các mục khác là cấu hình.

RNN, chuỗi các bước khử nhiễu, và Transformer nhiều lớp giống nhau đều viết được bằng `scan`.

| Cần | Dùng | Lấy gradient ngược được? |
|---|---|---|
| chọn giá trị theo điều kiện, cả hai nhánh rẻ | `jnp.where` | được |
| chỉ chạy một trong hai nhánh | `lax.cond` | được |
| lặp số bước biết trước | `lax.scan` | được |
| lặp tới khi thỏa điều kiện | `lax.while_loop` | **không** (forward mode thì được) |

`while_loop` không lấy gradient ngược được vì không biết trước số bước, nên không biết cấp bao nhiêu bộ nhớ để giữ giá trị trung gian.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Lần gọi đầu: trace, biên dịch, cất. Các lần sau dùng lại nếu shape, kiểu số, cấu trúc và tham số static không đổi.
    2. Tham số static thì được dùng trong `if` và `range`, đổi lại mỗi giá trị là một lần biên dịch.
    3. Vòng lặp dài thì dùng `scan`: một dòng jaxpr thay vì hàng nghìn.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [C4](04-tu-viet-jax.md).

---

## 5. Chạy không đồng bộ, và cách đo thời gian

JAX cũng trả về ngay trong khi thiết bị còn đang tính, giống PyTorch trên GPU (bài [B6](../b-torch/06-duong-di-cua-mot-op.md) mục 4). Vì vậy khi đo thời gian phải làm hai việc. Một là bỏ lần gọi đầu, vì lần đó có cả trace và biên dịch. Hai là gọi `.block_until_ready()` trên kết quả, để Python đợi tới khi thiết bị tính xong:

```python
import time

import jax
import jax.numpy as jnp

f = jax.jit(lambda x: x @ x)
x = jnp.ones((200, 200))
start = time.perf_counter()
f(x).block_until_ready()
first = time.perf_counter() - start
start = time.perf_counter()
f(x).block_until_ready()
print("lần đầu lâu hơn vì có biên dịch:", first > time.perf_counter() - start)
```

```text
lần đầu lâu hơn vì có biên dịch: True
```

## 6. Dùng lại bộ nhớ của input: `donate_argnums`

Vì mảng không sửa được, `params = step(params, grads)` cần chỗ cho cả bản cũ lẫn bản mới. Với mô hình chiếm nửa bộ nhớ GPU thì không đủ. `donate_argnums` báo cho JAX rằng ta sẽ không dùng lại input đó, nên nó được ghi kết quả đè lên:

```python
import jax
import jax.numpy as jnp

update = jax.jit(lambda p, g: p - 0.1 * g, donate_argnums=0)
old = jnp.ones(3)
new = update(old, jnp.ones(3))
print(new)
try:
    print(old)
except RuntimeError as error:
    print("bản cũ:", error)
```

```text
[0.9 0.9 0.9]
bản cũ: Array has been deleted with shape=float32[3].
```

Đây là cách JAX có được lợi ích của in-place mà vẫn an toàn: đụng vào bản cũ thì báo lỗi rõ ràng, thay vì cho số sai.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Càng nhiều `jit` càng tốt."** Đặt `jit` ở ngoài cùng, bọc cả bước huấn luyện, thì XLA mới thấy được toàn bộ để gộp. `jit` từng hàm nhỏ tạo ranh giới không cần thiết.
    - **"`lax.cond` luôn chỉ chạy một nhánh."** Bên trong `vmap`, nếu điều kiện phụ thuộc vào input có trục batch thì mỗi phần tử có thể cần một nhánh khác nhau. Khi đó `cond` bị đổi thành kiểu `jnp.where`: **cả hai** nhánh đều chạy, rồi mới chọn.
    - **"Biên dịch lại thì có cảnh báo."** Không. Chỉ thấy chậm. Đặt `jax_log_compiles` thành `True` để in ra mỗi lần biên dịch.

## 8. Câu hỏi phỏng vấn

??? question "Bước huấn luyện JAX chạy nhanh, thỉnh thoảng có một bước mất hàng chục giây. Vì sao?"
    Biên dịch lại. Thường do một batch có shape khác: câu dài hơn, hoặc batch cuối epoch bị thiếu. Bật `jax_log_compiles` để biết hàm nào và shape nào. Sửa bằng bucketing hoặc bỏ batch lẻ.

??? question "Khi nào dùng `lax.scan` cho các lớp của Transformer? Được gì, mất gì?"
    Khi các lớp có cùng cấu trúc. Xếp tham số của mọi lớp thành mảng có thêm trục lớp ở đầu rồi `scan` qua. Được: thời gian biên dịch gần như không phụ thuộc số lớp, và dễ kết hợp với checkpointing từng lớp. Mất: khó làm lớp này khác lớp kia, và XLA không tối ưu được xuyên qua ranh giới hai lớp.

??? question "`jnp.where` và `lax.cond` khác nhau thế nào?"
    `where` tính cả hai bên rồi chọn từng phần tử, điều kiện có thể là mảng. `cond` nhận một điều kiện là số, chỉ chạy một nhánh (khi không nằm trong `vmap`). Nhánh rẻ thì `where` tốt hơn vì không có rẽ nhánh. Nhánh đắt thì `cond`.

## 9. Bài tập

1. **(Cơ bản)** Đoán số lần trace: `f` đã `jit`, gọi lần lượt với `{"a": x}`, `{"a": x, "b": x}`, `{"b": x, "a": x}`, `[x]`, trong đó `x = jnp.ones(3)`.

??? success "Lời giải"
    Ba. Dict được trải ra theo khóa đã xếp thứ tự, nên cái thứ hai và thứ ba cùng cấu trúc. List có cấu trúc khác.

2. **(Trung bình)** Viết RNN $h_t=\tanh(Wh_{t-1}+Ux_t)$ bằng `scan`, trả về mọi $h_t$.

??? success "Lời giải"
    ```python
    import jax
    import jax.numpy as jnp


    def rnn(W, U, h0, xs):
        def step(h, x):
            h = jnp.tanh(W @ h + U @ x)
            return h, h  # trạng thái mới, và output của bước này

        return jax.lax.scan(step, h0, xs)[1]


    print(rnn(jnp.eye(2), jnp.ones((2, 3)), jnp.zeros(2), jnp.ones((5, 3))).shape)  # (5, 2)
    ```

3. **(Khó)** Viết lại `while_loop` lặp tối đa $N$ bước bằng `scan` để lấy gradient được.

??? success "Lời giải"
    Chạy đủ $N$ bước, trạng thái có thêm cờ `done`. Ở mỗi bước tính trạng thái mới rồi `jnp.where(done, cũ, mới)` cho từng leaf. Cái giá là luôn tính đủ $N$ bước. Đây là cách làm chung khi muốn đổi số bước động lấy shape cố định.
