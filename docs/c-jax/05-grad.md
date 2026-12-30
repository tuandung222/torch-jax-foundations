# C5. Bên trong `jax.grad`

!!! abstract "Học xong bài này"
    - Giải thích được vì sao JAX chỉ cần quy tắc forward mode mà vẫn có reverse mode.
    - Tự làm được hai bước *linearize* và *transpose* bằng tay trên một hàm nhỏ.
    - Dùng `custom_vjp`, `stop_gradient`, `checkpoint` đúng chỗ.

    **Cần biết trước:** bài [A2](../a-dao-ham/02-forward-reverse.md), [C4](04-tu-viet-jax.md).

    **Cách đọc:** mục 1 đến 4 là phần chính. Mục 5 và 6 là công cụ, đọc khi cần.

!!! predict "Dự đoán trước khi đọc"
    1. $y=5x$. Nếu $x$ nhích $v$ thì $y$ nhích bao nhiêu? Nếu gradient theo $y$ là $u$ thì gradient theo $x$ là bao nhiêu? Có gì đáng chú ý?
    2. Cho $x$ nhích một mức $v$. Trong công thức tính mức nhích của $\sin(x)$ (tức JVP của nó), $v$ xuất hiện ở lũy thừa mấy?

## 1. Viết JVP, suy ra VJP

Mỗi phép tính có quy tắc JVP (forward mode) và quy tắc VJP (reverse mode). PyTorch viết sẵn VJP cho từng phép trong `derivatives.yaml`. JAX thì viết JVP cho từng phép, rồi **suy ra** VJP. Làm sao được?

Bắt đầu từ câu dự đoán đầu. $y=5x$: input nhích $v$ thì output nhích $5v$. Gradient theo $y$ là $u$ thì gradient theo $x$ là $5u$. Cùng một phép "nhân 5", chỉ khác chiều đi. Với ma trận: $y=Ax$ có JVP là $Av$, và VJP là $A^\top u$. Đi ngược một phép tuyến tính là nhân với ma trận **chuyển vị**.

Một chương trình gọi là **tuyến tính** theo $v$ nếu nó chỉ gồm các phép như nhân $v$ với số đã biết và cộng các kết quả lại. Nếu JVP là một chương trình như vậy thì muốn có VJP chỉ cần đi từ dòng cuối lên dòng đầu, và chuyển vị từng dòng. Mục 2 cho thấy JVP luôn tuyến tính. Mục 3 lấy chương trình đó ra, mục 4 chuyển vị nó.

## 2. JVP luôn tuyến tính theo tangent

*Tangent* là mức nhích của một giá trị khi input nhích (bài [C4](04-tu-viet-jax.md) mục 2). Lấy $f(x)=x\sin x$ tại $x=2$. Bảng dưới ghi từng bước của JVP, với $v$ là mức nhích của $x$. Dấu chấm trên đầu chỉ mức nhích: $\dot s$ là mức nhích của $s$.

| Tính giá trị | Tính mức nhích |
|---|---|
| $s=\sin2=0.909$ | $\dot s=\cos2\cdot v=-0.416\,v$ |
| $y=s\cdot2=1.819$ | $\dot y=\dot s\cdot2+0.909\cdot v$ |

Cột trái có sin, có nhân hai biến. Cột phải thì mọi hệ số đều là **số đã biết**, và $v$ chỉ xuất hiện ở bậc một. Đó là đáp án câu dự đoán thứ hai. Đạo hàm vốn là cách xấp xỉ hàm bằng một hàm tuyến tính, nên điều này đúng với mọi hàm.

## 3. Bước một: linearize

**Linearize** là chạy JVP, trong đó giá trị thì tính ngay, còn mọi thứ dính tới $v$ thì **ghi lại**. Kết quả là giá trị của hàm và một chương trình nhỏ chỉ gồm cột phải:

```python
from mini import trace as mj

out, linear = mj.linearize(lambda x: mj.sin(x) * x, 2.0)
print("giá trị:", round(float(out), 4))
print(linear)
```

```text
giá trị: 1.8186
{ lambda a:f64[] . let
    b:f64[] = mul -0.4161 a
    c:f64[] = mul b 2.0
    d:f64[] = mul 0.9093 a
    e:f64[] = add c d
  in e }
```

So với cột phải của bảng ở mục 2: input `a` chính là $v$, `b` là $\dot s$, `c` và `d` là hai số hạng của $\dot y$, còn `e` là $\dot y$. Không còn phép `sin` hay `cos` nào, vì $\cos2=-0.4161$ và $\sin2=0.9093$ đã được tính ra số.

Các con số $-0.4161$, $2.0$, $0.9093$ nằm sẵn trong chương trình như vậy chính là **giá trị trung gian phải giữ lại** cho backward, trong JAX gọi là *residuals*. Ở PyTorch chúng nằm trong các nút, dưới tên `_saved_self`, `_saved_result`.

Trong `mini.trace`, việc này do `PartialInterpreter` làm: phép nào có input chưa biết thì ghi, còn lại thì tính. JAX 0.12 gộp phần này với phần JVP vào một interpreter tên là `LinearizeTrace`, trong `interpreters/ad.py`.

## 4. Bước hai: transpose

Bây giờ đi **ngược** chương trình đó, từ dưới lên. Mỗi dòng tuyến tính có cách chuyển vị rất đơn giản:

| Dòng tuyến tính | Đi ngược, nhận $g$ ở output |
|---|---|
| `y = mul 5 x` | gửi $5g$ cho $x$ |
| `z = add x y` | gửi $g$ cho cả $x$ và $y$ |
| `y = reduce_sum x` | trải $g$ ra shape của $x$ |
| `y = broadcast x` | cộng $g$ dọc theo trục đã trải |

Làm bằng tay với chương trình ở mục 3, bắt đầu bằng $g=1$ ở `e`:

1. `e = add c d`: `c` nhận $1$, `d` nhận $1$.
2. `d = mul 0.9093 a`: `a` nhận $0.9093$.
3. `c = mul b 2.0`: `b` nhận $2$.
4. `b = mul -0.4161 a`: `a` nhận thêm $2\times(-0.4161)=-0.8323$.

Cộng lại: $0.9093-0.8323=0.0770$. Kiểm tra bằng công thức: $f'(x)=\sin x+x\cos x$, tại $2$ bằng $0.9093-0.8323=0.0770$.

```python
import jax
import jax.numpy as jnp

from mini import trace as mj

out, linear = mj.linearize(lambda x: mj.sin(x) * x, 2.0)
print("mini:", round(float(mj.transpose(linear, 1.0)[0]), 4))

out, push = jax.linearize(lambda x: jnp.sin(x) * x, 2.0)  # JAX cũng có hai bước này
pull = jax.linear_transpose(push, 2.0)
print("jax: ", round(float(pull(1.0)[0]), 4))
```

```text
mini: 0.077
jax:  0.077
```

Vậy:

$$
\texttt{grad}=\text{linearize}\;\to\;\text{transpose}\;\to\;\text{gọi với }1 .
$$

**Được gì từ cách làm này?**

- Mỗi phép chỉ cần **một** quy tắc đạo hàm, là JVP. Chỉ các phép tuyến tính, vốn ít, mới cần thêm quy tắc chuyển vị.
- Forward mode và reverse mode không thể mâu thuẫn nhau, vì cái sau sinh ra từ cái trước.
- Backward là một chương trình thường, nên `jit` tối ưu được chung với forward.

Bước transpose cũng cho thấy rõ cặp đối xứng ở bài [A3](../a-dao-ham/03-tu-viet-autograd.md): trải ra và cộng lại là chuyển vị của nhau.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Đạo hàm forward luôn là một chương trình tuyến tính theo mức nhích của input.
    2. `jax.grad`: linearize để có chương trình tuyến tính đó, rồi transpose để đi ngược.
    3. Các con số nằm sẵn trong chương trình tuyến tính là giá trị phải giữ cho backward (*residuals*).

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [C6](06-ghep-bien-doi.md).

---

## 5. Đổi gradient: `stop_gradient` và `custom_vjp`

`jax.lax.stop_gradient(x)` cho giá trị của `x` nhưng coi như hằng số khi lấy đạo hàm. Đây là `detach()` của JAX.

`custom_vjp` để tự viết cả forward và backward của một hàm. Ví dụ dưới làm lại straight-through estimator của bài [B4](../b-torch/04-hook-custom.md): forward làm tròn, backward coi như không làm tròn. Đoạn code so ba cách:

- `round_ste`, viết bằng `custom_vjp`.
- Một dòng dùng `stop_gradient`. Giá trị vẫn là $x+(\text{round}(x)-x)=\text{round}(x)$. Phần trong `stop_gradient` được coi là hằng số, nên gradient chỉ đi qua $x$ đầu tiên.
- `jnp.round` thường. Đồ thị của nó là các bậc thang phẳng nên gradient bằng 0.

```python
import jax
import jax.numpy as jnp


@jax.custom_vjp
def round_ste(x):
    return jnp.round(x)


def forward(x):
    return jnp.round(x), None  # (kết quả, thứ cần giữ lại)


def backward(residuals, g):
    return (g,)  # một gradient cho mỗi input


round_ste.defvjp(forward, backward)
print("custom_vjp:   ", jax.grad(lambda x: 3 * round_ste(x))(1.4))
print("stop_gradient:", jax.grad(lambda x: 3 * (x + jax.lax.stop_gradient(jnp.round(x) - x)))(1.4))
print("round thường: ", jax.grad(lambda x: 3 * jnp.round(x))(1.4))
```

```text
custom_vjp:    3.0
stop_gradient: 3.0
round thường:  0.0
```

Có `custom_vjp` thì mất forward mode cho hàm đó, vì JAX không biết JVP của nó. Cần cả hai thì dùng `custom_jvp`: viết JVP, để JAX suy ra VJP.

## 6. `jax.checkpoint`

Cùng ý với checkpointing của PyTorch, nhưng nhìn thấy được trong jaxpr. So gradient của $\sin(\sin x)$ khi có và không có checkpoint:

```python
import jax
import jax.numpy as jnp

f = lambda x: jnp.sin(jnp.sin(x))
print(jax.make_jaxpr(jax.grad(f))(1.0))
print(jax.make_jaxpr(jax.grad(jax.checkpoint(f)))(1.0))
```

```text
{ lambda ; a:f32[]. let
    b:f32[] = sin a
    c:f32[] = cos a
    _:f32[] = sin b
    d:f32[] = cos b
    e:f32[] = mul 1.0:f32[] d
    f:f32[] = mul e c
  in (f,) }
{ lambda ; a:f32[]. let
    b:f32[] = sin a
    _:f32[] = sin b
    c:f32[] = remat2[
      differentiated=True
      jaxpr={ lambda ; d:f32[] e:f32[]. let
          f:f32[] = sin d
          g:f32[] = cos d
          h:f32[] = cos f
          i:f32[] = mul e h
          j:f32[] = mul i g
        in (j,) }
      policy=None
      prevent_cse=True
    ] a 1.0:f32[]
  in (c,) }
```

Bản thường: `cos a` và `cos b` được tính ngay ở forward và giữ tới lúc dùng.

Bản checkpoint: forward chỉ tính hai phép `sin`, không giữ `cos` nào. Phần backward nằm trong khối `remat2[...]`. Dòng cuối của khối, `] a 1.0:f32[]`, cho biết khối nhận **input** `a` và gradient ban đầu `1.0`. Bên trong khối, hai thứ này mang tên `d` và `e`. Nhìn vào `jaxpr={...}` sẽ thấy `sin` và `cos` được tính lại từ `d`.

*Remat* là *rematerialization*, tức tính lại. `prevent_cse=True` cấm XLA gộp phép `sin` tính lại với phép `sin` đã tính ở forward, vì gộp thì lại phải giữ giá trị cũ.

`jax.checkpoint(f, policy=...)` cho chọn giữ loại phép nào. Chẳng hạn `jax.checkpoint_policies.dots_saveable` giữ kết quả các phép nhân ma trận và tính lại phần còn lại.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"JAX dựng tape giống PyTorch."** Có ghi lại, nhưng thứ được ghi là một chương trình tuyến tính, không phải danh sách nút gắn vào mảng. Không có `.grad`, không có `.backward()`.
    - **"`jax.grad` trả về gradient."** Nó trả về một **hàm** tính gradient. Quên gọi hàm đó là lỗi của người mới.
    - **"`grad` lấy đạo hàm theo mọi tham số của hàm."** Mặc định chỉ theo tham số **đầu tiên**. Dùng `argnums` để đổi.

## 8. Câu hỏi phỏng vấn

??? question "Autodiff của JAX và PyTorch khác nhau thế nào về bản chất?"
    PyTorch: mỗi phép có VJP viết sẵn, lúc forward ghi các nút, lúc backward một engine đi trên các nút đó. JAX: mỗi phép có JVP, `grad` tạo ra chương trình tuyến tính rồi chuyển vị thành chương trình backward. Hệ quả: gradient trong JAX là hàm thường, ghép được với `jit`, `vmap`, `grad`. PyTorch linh hoạt hơn khi dò lỗi và gắn hook, vì đồ thị tồn tại dưới dạng đối tượng lúc chạy.

??? question "Muốn trả thêm thông tin ngoài loss khi lấy gradient thì làm thế nào?"
    `jax.value_and_grad(f, has_aux=True)`, với `f` trả `(loss, aux)`. Kết quả là `((loss, aux), grads)`. `aux` dùng cho độ chính xác, trạng thái BatchNorm mới, logits. Trong PyTorch thì cứ trả thêm biến, vì `backward()` tách rời với hàm.

??? question "`grad` của $\sqrt{x^2+y^2}$ tại $(0,0)$ ra `nan`. Giải thích và sửa."
    `sqrt` có đạo hàm vô cùng tại 0, đạo hàm của $x^2$ tại 0 là 0, và $\infty\times0$ là `nan`. Sửa bằng cách thay input trước khi lấy căn: `sq = x**2 + y**2; safe = jnp.where(sq > 0, sq, 1.0); jnp.where(sq > 0, jnp.sqrt(safe), 0.0)`. Chỉ bọc `where` ở ngoài thì không đủ.

## 9. Bài tập

1. **(Cơ bản)** Làm bằng tay linearize và transpose cho $f(x,y)=xy+x$ tại $(2,3)$. Dùng `mini.trace` kiểm tra.

??? success "Lời giải"
    Chương trình tuyến tính: $c=3\dot x+2\dot y$, $e=c+\dot x$. Đi ngược với $1$: $\dot x$ nhận $3+1=4$, $\dot y$ nhận $2$. Kiểm tra: `mj.vjp(lambda x, y: x * y + x, 2.0, 3.0)[1](1.0)`.

2. **(Trung bình)** Dùng `custom_vjp` viết hàm `clip_grad(x, limit)`: forward trả nguyên `x`, backward kẹp gradient trong $[-\text{limit},\text{limit}]$. Gợi ý: `limit` không cần gradient, báo điều đó bằng `nondiff_argnums=(1,)`. Khi đó JAX gọi hàm backward với `limit` ở vị trí đầu tiên, rồi mới tới phần đã lưu và gradient.

??? success "Lời giải"
    ```python
    from functools import partial

    import jax
    import jax.numpy as jnp


    @partial(jax.custom_vjp, nondiff_argnums=(1,))
    def clip_grad(x, limit):
        return x


    clip_grad.defvjp(lambda x, limit: (x, None), lambda limit, res, g: (jnp.clip(g, -limit, limit),))
    print(jax.grad(lambda x: 100 * clip_grad(x, 1.0))(2.0))  # 1.0
    ```

3. **(Khó)** Vì sao `transpose` trong `mini.trace` báo lỗi nếu gặp `sin`? Có khi nào `linearize` sinh ra dòng `sin` không?

??? success "Lời giải"
    `sin` không tuyến tính nên không có chuyển vị. `linearize` không bao giờ sinh ra nó: quy tắc JVP của `sin` tính `cos(x)` từ **giá trị**, vốn đã biết nên được tính ngay, và chỉ ghi lại phép nhân với tangent. Nếu một quy tắc JVP viết sai, chẳng hạn trả `sin(dx)`, lỗi này sẽ bắt được.
