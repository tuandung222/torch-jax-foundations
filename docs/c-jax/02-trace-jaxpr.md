# C2. Trace và jaxpr

!!! abstract "Học xong bài này"
    - Giải thích được JAX lấy đồ thị từ hàm Python bằng cách nào.
    - Đọc được jaxpr.
    - Nhìn một lỗi có chữ *Tracer* là biết nguyên nhân và cách sửa.

    **Cần biết trước:** bài [C1](01-ham-thuan.md) mục 2.

    **Cách đọc:** đọc hết. Đây là bài quan trọng nhất của phần C, mọi bài sau đều dựa vào nó.

!!! predict "Dự đoán trước khi đọc"
    1. Trong hàm được `jit`, `print(x)` in ra gì? Còn `print(x.shape)`?
    2. `if x.shape[0] > 10:` trong `jit` có lỗi không? Còn `if x > 10:`?

## 1. Lấy đồ thị bằng cách gọi hàm với một vật thế chỗ

Làm sao biết một hàm Python gồm những phép tính nào, mà không phải đọc mã nguồn của nó? Cách của JAX: **gọi hàm đó với một vật giả vờ là mảng**, và mỗi khi ai làm phép tính trên vật ấy thì ghi lại.

Tự làm thử trong vài dòng, với `f(a, b) = a * b + a`:

```python
class Fake:
    log = []

    def __init__(self, name):
        self.name = name

    def _record(self, op, other):
        out = Fake("cdefgh"[len(Fake.log)])
        Fake.log.append(f"{out.name} = {op} {self.name} {other.name}")
        return out

    def __add__(self, other):
        return self._record("add", other)

    def __mul__(self, other):
        return self._record("mul", other)


def f(a, b):
    return a * b + a


out = f(Fake("a"), Fake("b"))
print(*Fake.log, sep="\n")
print("kết quả là", out.name)
```

```text
c = mul a b
d = add c a
kết quả là d
```

Hàm `f` không biết gì về việc này. Nó cứ gọi `*` và `+` như thường, còn Python thì chuyển các phép đó tới `Fake`. Vật thế chỗ như vậy gọi là **tracer**, và việc chạy hàm với tracer gọi là **trace**.

Bây giờ so với JAX:

```python
import jax

print(jax.make_jaxpr(lambda a, b: a * b + a)(2.0, 3.0))
```

```text
{ lambda ; a:f32[] b:f32[]. let c:f32[] = mul a b; d:f32[] = add c a in (d,) }
```

Cùng một thứ. Bản ghi của JAX gọi là **jaxpr** (*JAX expression*).

## 2. Đọc jaxpr

Đọc lại dòng vừa in, từ trái sang:

- `lambda ; a:f32[] b:f32[]`: hai input, kiểu float32, shape rỗng tức là một số. Phía trước dấu `;` đầu tiên dành cho các mảng mà hàm dùng nhưng không nhận qua tham số. Ở đây không có mảng nào như vậy nên để trống.
- `let ...`: các phép tính. `c:f32[] = mul a b` đọc là: nhân `a` với `b`, đặt tên kết quả là `c`. Khi in gọn trên một dòng, các phép cách nhau bằng dấu `;`. Mỗi biến được gán **đúng một lần**, không bao giờ bị sửa.
- `in (d,)`: kết quả.

Điều quan trọng nhất: **tracer biết shape và kiểu số, không biết giá trị**. Chữ `f32[3]` có trong jaxpr, còn con số bên trong thì không. Vì vậy một jaxpr dùng được cho mọi input cùng shape và kiểu.

Thử một hàm có vòng lặp và câu `if` của Python:

```python
import jax
import jax.numpy as jnp


def f(x, power):
    out = jnp.ones_like(x)
    for _ in range(power):
        out = out * x
    if x.ndim == 1:
        out = out.sum()
    return out


print(jax.make_jaxpr(f, static_argnums=1)(jnp.ones(3), 2))
```

```text
{ lambda ; a:f32[3]. let
    b:f32[3] = broadcast_in_dim 1.0:f32[]
    c:f32[3] = mul b a
    d:f32[3] = mul c a
    e:f32[] = reduce_sum[axes=(0,) out_sharding=None] d
  in (e,) }
```

`static_argnums=1` báo rằng tham số ở vị trí 1 (đếm từ 0), tức `power`, là số Python thường, biết trước khi trace (bài [C3](03-jit.md)). Cách đọc bản ghi:

- `1.0:f32[]` là một hằng số viết thẳng vào chương trình. `broadcast_in_dim` chép nó ra thành mảng 3 phần tử.
- Phần trong ngoặc vuông sau tên phép là tùy chọn của phép đó. `reduce_sum[axes=(0,) ...]` là tổng theo trục 0. `out_sharding` chỉ có nghĩa khi chạy trên nhiều thiết bị, ở đây bỏ qua.

Vòng `for` và câu `if` **biến mất**. Chúng đã chạy xong lúc trace, chỉ còn lại các phép tính mà chúng gây ra. Vòng lặp 1000 lần thì jaxpr có 1000 dòng. Ta sẽ quay lại chuyện này ở bài C3.

## 3. Giá trị nào biết được lúc trace

Trong lúc trace, có hai loại giá trị cùng tồn tại:

| | Biết lúc trace (*static*) | Chưa biết (*traced*) |
|---|---|---|
| Gồm | shape, kiểu số, số chiều, cấu trúc pytree, số và chuỗi viết sẵn trong code hoặc truyền qua tham số static | giá trị trong mảng input, số Python truyền qua tham số thường, và mọi thứ tính từ chúng |
| Dùng trong `if`, `range`, shape | được | **lỗi** |

Đáp án hai câu dự đoán: `print(x)` in ra tracer (kiểu và shape, không có số), `print(x.shape)` in ra shape thật. `if x.shape[0] > 10` chạy bình thường, `if x > 10` thì lỗi.

```python
import jax


@jax.jit
def f(x):
    print("x là", x, "| shape", x.shape)
    if x > 10:
        return x
    return -x


try:
    f(3.0)
except jax.errors.TracerBoolConversionError as error:
    print(type(error).__name__)
    print(str(error).split("\n")[0])
```

```text
x là JitTracer(~float32[]) | shape ()
TracerBoolConversionError
Attempted boolean conversion of traced array with shape bool[].
```

Dòng đầu cho thấy `x` là một tracer. Dấu `~` trước `float32` là cách in gọn của `weak_type`, bỏ qua được như ở bài [A2](../a-dao-ham/02-forward-reverse.md).

Câu `if` thì buộc phải lỗi. JAX đang ghi **một** bản dùng cho mọi `x`. Câu hỏi "`x` có lớn hơn 10 không" chưa có câu trả lời, nên không biết ghi nhánh nào.

## 4. Bốn lỗi hay gặp và cách sửa

```python
import jax
import jax.numpy as jnp
import numpy as np

cases = {
    "rẽ nhánh theo giá trị": lambda x: x if x.sum() > 0 else -x,
    "shape phụ thuộc giá trị": lambda x: jnp.zeros(x[0].astype(int)),
    "chọn theo mask": lambda x: x[x > 0],
    "gọi numpy": lambda x: np.sin(x),
}
for name, f in cases.items():
    try:
        jax.jit(f)(jnp.ones(3))
    except Exception as error:
        print(f"{name:24}", type(error).__name__)
```

```text
rẽ nhánh theo giá trị    TracerBoolConversionError
shape phụ thuộc giá trị  TypeError
chọn theo mask           NonConcreteBooleanIndexError
gọi numpy                TracerArrayConversionError
```

| Lỗi | Vì sao | Sửa |
|---|---|---|
| `if x > 0` | cần giá trị để chọn nhánh | `jnp.where(x > 0, a, b)`, hoặc `jax.lax.cond`, bản `if` của JAX (bài [C3](03-jit.md)) |
| `jnp.zeros(n)` với `n` là input | shape phải biết lúc trace | cho `n` thành static (`static_argnums`), hoặc luôn tạo mảng cỡ lớn nhất có thể cần rồi che phần thừa |
| `x[x > 0]` | số phần tử của kết quả phụ thuộc giá trị | `jnp.where(x > 0, x, 0)`, giữ nguyên cỡ |
| `np.sin(x)` | numpy cần số thật | `jnp.sin(x)` |

Một lỗi thứ năm khó tìm hơn là **leaked tracer**: cất một giá trị trung gian ra biến bên ngoài rồi dùng sau khi trace đã xong.

```python
import jax

saved = []


@jax.jit
def f(x):
    h = x * 2
    saved.append(h)  # thứ được cất là tracer, không phải số
    return h + 1


f(1.0)
try:
    print(saved[0] + 1)
except jax.errors.UnexpectedTracerError as error:
    print(type(error).__name__)
```

```text
UnexpectedTracerError
```

Muốn lấy `h` ra thì trả nó về cùng kết quả.

## 5. Jaxpr của `grad`

Vì `jax.grad(f)` cũng là một hàm Python, ta trace được nó:

```python
import jax

print(jax.make_jaxpr(jax.grad(lambda a, b: a * b + a))(2.0, 3.0))
```

```text
{ lambda ; a:f32[] b:f32[]. let
    c:f32[] = mul a b
    _:f32[] = add c a
    d:f32[] = mul 1.0:f32[] b
    e:f32[] = add_any 1.0:f32[] d
  in (e,) }
```

Đọc từng dòng:

- Hai dòng đầu là forward. Tên `_` nghĩa là kết quả không ai dùng, XLA sẽ bỏ dòng đó đi.
- Hai dòng sau là đường về. Số `1.0` là gradient của output theo chính nó, tức giá trị bắt đầu của chiều ngược.
- Dòng `d` là đường qua phép nhân: $1\times b$.
- Dòng `e` cộng thêm đường đi thẳng từ `a` tới phép cộng, đóng góp $1$. Kết quả là $b+1$.

Phép cộng gradient từ nhiều đường có tên riêng là `add_any`. Đây chính là bước "cộng các đường" của bài [A1](../a-dao-ham/01-do-thi.md).

PyTorch làm khác hẳn: một **engine** đi trên đồ thị lúc chạy để tính gradient. Trong JAX, phần tính gradient cũng là một **chương trình** như mọi chương trình khác. Vì vậy ta có thể `jit` nó, `vmap` nó, hoặc lấy `grad` của nó thêm lần nữa.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. JAX gọi hàm của ta với tracer để ghi lại các phép tính thành jaxpr.
    2. Tracer biết shape và kiểu số, không biết giá trị. `if`, `range`, shape chỉ được dựa vào thứ biết lúc trace.
    3. Vòng `for` và `if` của Python chạy lúc trace rồi biến mất, chỉ để lại các phép tính.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"JAX đọc mã nguồn hoặc bytecode của hàm."** Đó là cách của TorchDynamo. JAX chỉ gọi hàm và quan sát.
    - **"Không được dùng `if` trong JAX."** Được, nếu điều kiện dựa vào shape, kiểu số hay tham số static.
    - **"Dùng `jax.grad` mà không có `jit` thì không có tracer."** Vẫn có. Nhưng `grad` một mình thì tracer mang theo giá trị thật, nên `if x > 0` chạy được. Thêm `jit` vào thì mới lỗi.

## 7. Câu hỏi phỏng vấn

??? question "So sánh cách lấy đồ thị của `jax.jit`, `torch.jit.trace` và `torch.compile`."
    `jax.jit` và `torch.jit.trace` đều chạy thử hàm và quan sát. Khác ở chỗ JAX dùng vật không có giá trị, nên `if` trên giá trị báo lỗi ngay, còn `torch.jit.trace` dùng tensor thật, nên `if` bị đóng cứng một nhánh, chỉ kèm một `TracerWarning`. (Bản PyTorch 2.16 đã bỏ `torch.jit.trace` khỏi API công khai, nhưng câu hỏi này vẫn có thể gặp.) `torch.compile` đọc bytecode, nên thấy được cả `if` và tự ngắt đồ thị ở đó.

??? question "Vì sao `x[mask]` lỗi trong `jit` mà `x[idx]` thì không?"
    Shape của `x[idx]` bằng shape của `idx`, biết lúc trace. Shape của `x[mask]` bằng số phần tử `True`, chỉ biết khi có giá trị. XLA cần mọi shape cố định để cấp bộ nhớ và sinh code. Cách thay thế: giữ nguyên cỡ và nhân với mask, hoặc `jnp.nonzero(mask, size=k)` với `k` là cỡ tối đa.

??? question "Cùng một hàm, bỏ `jit` thì chạy, thêm `jit` thì lỗi. Vì sao?"
    Không có `jit`, từng phép chạy ngay với giá trị thật. Có `jit`, giá trị bị giấu. Hàm đang lén dùng một giá trị ở lúc trace: trong `if`, trong shape, chuyển qua `float()` hay `np.array`. Đọc dòng lỗi rồi hỏi: chỗ này có thật cần giá trị không, hay chỉ cần shape?

## 8. Bài tập

1. **(Cơ bản)** Viết ra jaxpr của `lambda x: jnp.sum(jnp.exp(x) * x)` với `x` cỡ 3 bằng tay, rồi so với `make_jaxpr`.

??? success "Lời giải"
    Ba dòng: `b = exp a`, `c = mul b a`, `d = reduce_sum[axes=(0,)] c`, đều cỡ `f32[3]` trừ dòng cuối là `f32[]`.

2. **(Trung bình)** Viết lại hàm sau cho chạy được trong `jit`: `def relu_or_leaky(x, alpha): return x if x > 0 else alpha * x`, với `x` là một số. Bản mới có chạy được với mảng không?

??? success "Lời giải"
    `jnp.where(x > 0, x, alpha * x)`. Chạy được cả với mảng, trong khi bản gốc thì không. Cả hai nhánh đều được tính, nên nếu một nhánh có thể cho `nan` thì phải cẩn thận với gradient (bài A4).

3. **(Khó)** Mở rộng lớp `Fake` ở mục 1 để ghi được đồ thị cho `f(a, 3.0)` và `f(3.0, a)`, trong đó một input là số thường.

??? success "Lời giải"
    Trong `_record`, lấy tên bằng `getattr(other, "name", other)`. Với `3.0 * a`, Python thử `float.__mul__` trước, không được thì gọi `Fake.__rmul__`, nên phải thêm `__radd__` và `__rmul__`. JAX làm đúng như vậy.
