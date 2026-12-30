# C6. Ghép các phép biến đổi

!!! abstract "Học xong bài này"
    - Tính được gradient của từng mẫu, tích Hessian với vector, cả ma trận Jacobian, mỗi thứ trong một dòng.
    - Biết nên đặt `jit` ở đâu trong chuỗi ghép.
    - Làm được những việc đó trong PyTorch với `torch.func`.

    **Cần biết trước:** bài [C4](04-tu-viet-jax.md), [C5](05-grad.md).

    **Cách đọc:** mục 1 đến 3 là phần chính. Mục 4 và 5 là hai ứng dụng.

!!! predict "Dự đoán trước khi đọc"
    1. `jax.grad` của loss trung bình trên batch 32 cho một gradient. Có cách nào lấy ra 32 gradient riêng mà không chạy 32 lần?
    2. `jax.vmap(jax.grad(f))` và `jax.grad(jax.vmap(f))`: cái nào hợp lệ?

## 1. Gradient của từng mẫu

Mô hình $\hat y=wx$ với $w=1$. Hai mẫu: $(x,y)=(1,3)$ và $(2,3)$. Loss của mỗi mẫu là $(wx-y)^2$, gradient là $2x(wx-y)$:

- mẫu đầu: $2\cdot1\cdot(1-3)=-4$
- mẫu sau: $2\cdot2\cdot(2-3)=-4$

Cả hai bằng $-4$, trung bình cũng $-4$. Đổi mẫu sau thành $y=5$ thì gradient của nó là $-12$, trung bình là $-8$, và nhìn vào số $-8$ thì không biết mẫu nào gây ra. Cần gradient từng mẫu khi muốn: clip từng mẫu (*differential privacy*), tìm mẫu nhãn sai, đo độ nhiễu của gradient.

Cách nghĩ trong JAX: viết hàm cho **một** mẫu, lấy `grad`, rồi `vmap`.

```python
import jax
import jax.numpy as jnp


def loss(w, x, y):  # một mẫu
    return (w * x - y) ** 2


x, y = jnp.array([1.0, 2.0]), jnp.array([3.0, 5.0])
per_sample = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))
print(per_sample(1.0, x, y))
```

```text
[ -4. -12.]
```

`in_axes=(None, 0, 0)`: `w` dùng chung, còn `x` và `y` có trục batch ở đầu.

Đáp án câu dự đoán thứ hai: `vmap(grad(f))` hợp lệ. `grad(vmap(f))` báo lỗi vì `vmap(f)` trả về một vector loss, mà `grad` cần hàm trả về một số. Muốn để `grad` ở ngoài thì phải lấy trung bình vector đó trước, và khi ấy chỉ còn một gradient chung cho cả batch.

**Giá phải trả:** gradient từng mẫu chiếm bộ nhớ gấp batch size lần gradient thường. Với mô hình lớn thì không chứa nổi, phải tính theo từng phần nhỏ.

## 2. Tích Hessian với vector

Như bài [A2](../a-dao-ham/02-forward-reverse.md) mục 6, $Hv$ là đạo hàm của gradient theo hướng $v$:

```python
import jax
import jax.numpy as jnp


def hvp(f, x, v):
    return jax.jvp(jax.grad(f), (x,), (v,))[1]


f = lambda x: x[0] ** 2 * x[1]  # Hessian tại (2, 3) là [[6, 4], [4, 0]]
x = jnp.array([2.0, 3.0])
print("Hv:     ", hvp(f, x, jnp.array([1.0, 0.0])))
print("Hessian:", jax.hessian(f)(x).tolist())
```

```text
Hv:      [6. 4.]
Hessian: [[6.0, 4.0], [4.0, 0.0]]
```

Hai số đầu ra đúng bằng cột đầu của Hessian, vì $v=(1,0)$. `hvp` không tạo ma trận Hessian nào. Với một triệu tham số nó vẫn chỉ tốn vài lần một gradient. `jax.hessian` thì tạo cả bảng, chỉ dùng cho hàm ít biến.

`jacfwd(f)` là `vmap` của JVP trên các vector đơn vị, `jacrev(f)` là `vmap` của VJP. Chọn theo cỡ như bài A2: ít input thì `jacfwd`, ít output thì `jacrev`. `jax.hessian` là `jacfwd(jacrev(f))`.

## 3. Đặt `jit` ở đâu

`jit(vmap(grad(f)))` và `vmap(grad(jit(f)))` cho cùng kết quả. Nên để `jit` **ngoài cùng**. Với `vmap(grad(jit(f)))`, chỉ phần nằm trong `jit` được biên dịch, còn những phép mà `grad` và `vmap` thêm vào ở ngoài thì chạy rời từng phép một.

Jaxpr cho thấy vì sao. Trong đó `jit` hiện ra như một khối con, và mỗi khối được biên dịch riêng. `grad` hay `vmap` đi qua thì đổi các phép bên trong khối, còn phép nào nằm ngoài khối thì vẫn ở ngoài. Khi đọc, lưu ý tên biến trong khối chỉ có nghĩa bên trong khối. Dòng `] a` ở cuối khối mới cho biết input truyền vào:

```python
import jax
import jax.numpy as jnp

print(jax.make_jaxpr(jax.jit(lambda x: jnp.sin(x) + 1))(1.0))
```

```text
{ lambda ; a:f32[]. let
    b:f32[] = jit[
      name=<lambda>
      jaxpr={ lambda ; a:f32[]. let
          c:f32[] = sin a
          b:f32[] = add c 1.0:f32[]
        in (b,) }
    ] a
  in (b,) }
```

Trong thực tế: một `jit` bọc cả bước huấn luyện, gồm forward, backward và cập nhật.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Viết hàm cho một mẫu rồi ghép: `vmap(grad(loss), in_axes=(None, 0, 0))` cho gradient từng mẫu.
    2. `jvp(grad(f))` cho tích Hessian với vector mà không tạo Hessian.
    3. `jit` để ngoài cùng, bọc cả bước huấn luyện.

## 4. Huấn luyện nhiều mô hình cùng lúc

Cả quá trình huấn luyện cũng chỉ là một hàm: nhận learning rate, trả về loss cuối. Đã là hàm thì `vmap` được. Dưới đây, `train(lr)` huấn luyện 50 bước bằng `scan`, rồi `vmap` chạy nó với 4 learning rate cùng lúc:

```python
import jax
import jax.numpy as jnp

x = jnp.linspace(-1, 1, 32)
y = 3 * x + 1


def loss(params):
    w, b = params
    return jnp.mean((w * x + b - y) ** 2)


def train(lr):
    def step(params, _):
        value, grads = jax.value_and_grad(loss)(params)
        return jax.tree.map(lambda p, g: p - lr * g, params, grads), value

    params, losses = jax.lax.scan(step, (0.0, 0.0), None, length=50)
    return loss(params)


rates = jnp.array([0.001, 0.01, 0.1, 0.5])
final = jax.jit(jax.vmap(train))(rates)
print(
    "tốt nhất:",
    rates[final.argmin()],
    "| loss giảm dần theo lr:",
    bool((jnp.diff(final) < 0).all()),
)
```

```text
tốt nhất: 0.5 | loss giảm dần theo lr: True
```

Bên trong là `grad` trong `scan` trong `vmap` trong `jit`. Không có dòng nào viết riêng cho việc chạy bốn mô hình. Với mô hình nhỏ, cách này nhanh hơn nhiều so với chạy lần lượt.

## 5. Cùng việc đó trong PyTorch

`torch.func` mang các phép biến đổi này sang PyTorch. Khó khăn là `nn.Module` giữ tham số **bên trong**, trong khi `grad` cần hàm nhận tham số từ ngoài. `functional_call(model, params, (x,))` giải quyết chỗ này: nó chạy `model(x)`, nhưng dùng các tensor trong dict `params` thay cho tham số của chính `model`:

```python
import torch
from torch.func import functional_call, grad, vmap

model = torch.nn.Linear(3, 1)
params = {name: p.detach() for name, p in model.named_parameters()}


def loss(params, x, y):  # một mẫu
    return (functional_call(model, params, (x,)) - y).square().mean()


x, y = torch.randn(8, 3), torch.randn(8, 1)
per_sample = vmap(grad(loss), in_dims=(None, 0, 0))(params, x, y)
print({name: tuple(g.shape) for name, g in per_sample.items()})

batch = torch.nn.functional.mse_loss(model(x), y)
batch.backward()
print(
    "trung bình bằng gradient của batch:",
    torch.allclose(per_sample["weight"].mean(0), model.weight.grad, atol=1e-6),
)
```

```text
{'weight': (8, 1, 3), 'bias': (8, 1)}
trung bình bằng gradient của batch: True
```

Có vài giới hạn. Phép ngẫu nhiên trong `vmap` cần khai báo thêm (`randomness="different"`). Ghi in-place một giá trị có batch vào tensor không có batch thì báo lỗi. BatchNorm không dùng được, vì nó trộn các mẫu trong batch với nhau nên "gradient của một mẫu" không còn nghĩa.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Gradient từng mẫu thì phải chạy batch size bằng 1."** Đúng về kết quả, nhưng `vmap` làm cả batch trong một lượt.
    - **"Đạo hàm bậc hai thì phải có ma trận Hessian."** Phần lớn giải thuật chỉ cần $Hv$.
    - **"`vmap` thêm trục batch vào mọi thứ."** Chỉ những gì phụ thuộc vào input có trục batch.

## 7. Câu hỏi phỏng vấn

??? question "Lấy gradient từng mẫu trong PyTorch mà không dùng `vmap` thì có cách nào?"
    Với lớp tuyến tính, gradient của trọng số là $\sum_i x_i\bar y_i^\top$. PyTorch đã có sẵn $x_i$ và $\bar y_i$, chỉ là cộng mất. Dùng forward hook lấy $x$, backward hook lấy $\bar y$, rồi `einsum("bi,bo->boi", x, y_bar)` (nếu loss lấy trung bình theo batch thì nhân lại với $B$). Thư viện Opacus làm theo hướng này. Cách này nhanh nhưng phải viết riêng cho từng loại lớp. Chỉ cần **chuẩn** của gradient từng mẫu thì còn rẻ hơn: với lớp tuyến tính, $\lVert x_i\bar y_i^\top\rVert=\lVert x_i\rVert\,\lVert\bar y_i\rVert$.

??? question "Ước lượng trị riêng lớn nhất của Hessian cho mạng 10 triệu tham số thế nào?"
    Power iteration với `hvp`: bắt đầu từ $v$ ngẫu nhiên, lặp $v\leftarrow Hv/\lVert Hv\rVert$. Mỗi bước tốn vài lần một gradient và không cần lưu $H$. Nó hội tụ về trị riêng có giá trị tuyệt đối lớn nhất.

??? question "MAML cần gradient đi xuyên qua một bước gradient descent. Trong JAX và PyTorch viết thế nào?"
    JAX: viết `inner(params)` trả về `params - lr * grad(loss)(params)`, rồi `grad` của `lambda p: loss_test(inner(p))`. PyTorch: `autograd.grad(..., create_graph=True)` cho bước trong, rồi dùng tham số mới qua `functional_call`. Quên `create_graph=True` thì phần đạo hàm bậc hai mất mà không có lỗi, thành bản xấp xỉ bậc nhất.

## 8. Bài tập

1. **(Cơ bản)** `f(W, x)` nhận ma trận $W$ và vector $x$. Viết hàm chạy cho batch 5 ma trận và batch 7 vector, trả kết quả cho mọi cặp.

??? success "Lời giải"
    `jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))`. Kết quả có trục đầu là 5, trục sau là 7.

2. **(Trung bình)** Clip gradient từng mẫu về chuẩn tối đa 1 rồi lấy trung bình (bước chính của DP-SGD).

??? success "Lời giải"
    ```python
    import jax
    import jax.numpy as jnp


    def clipped_mean(loss, w, xs, ys, limit=1.0):
        def one(x, y):
            g = jax.grad(loss)(w, x, y)
            return g * jnp.minimum(1.0, limit / (jnp.linalg.norm(g) + 1e-12))

        return jax.vmap(one)(xs, ys).mean(axis=0)


    loss = lambda w, x, y: (w @ x - y) ** 2
    print(clipped_mean(loss, jnp.zeros(2), jnp.array([[3.0, 4.0], [0.1, 0.0]]), jnp.ones(2)))
    ```

    Mẫu đầu có gradient $(-6,-8)$, bị co lại còn $(-0.6,-0.8)$. Mẫu sau $(-0.2,0)$ giữ nguyên.

3. **(Khó)** Tính đường chéo của Hessian cho hàm $n$ biến mà không tạo cả bảng trong bộ nhớ cùng lúc.

??? success "Lời giải"
    Phần tử $H_{ii}=e_i^\top He_i$. Dùng `jax.lax.map(lambda i: hvp(f, x, eye_i)[i], jnp.arange(n))`: chạy tuần tự $n$ lần `hvp`, mỗi lần chỉ giữ một vector. Với `vmap` thì nhanh hơn nhưng tốn bộ nhớ $n^2$. Trường hợp tổng quát không có cách nào rẻ hơn $n$ lần, nên thực tế hay dùng ước lượng Hutchinson: trung bình của $v\odot Hv$ với $v$ ngẫu nhiên gồm $\pm1$.
