# C7. Vòng huấn luyện và nhiều thiết bị

!!! abstract "Học xong bài này"
    - Viết được một vòng huấn luyện JAX hoàn chỉnh, có Adam, mà không dùng thư viện nào khác.
    - Biết Flax, Equinox, Optax lo phần nào.
    - Chia dữ liệu và tham số ra nhiều thiết bị bằng `Mesh` và `NamedSharding`.

    **Cần biết trước:** bài [C1](01-ham-thuan.md), [C3](03-jit.md).

    **Cách đọc:** mục 1 và 2 cho mọi người. Mục 3 và 4 cho vị trí huấn luyện mô hình lớn.

!!! predict "Dự đoán trước khi đọc"
    1. Không có `optimizer.step()`, trạng thái của Adam nằm ở đâu?
    2. Có 4 thiết bị, mỗi thiết bị giữ một phần tư batch. Ai cộng gradient lại?

## 1. Cả vòng huấn luyện trong một trang

Đoạn code dưới khá dài, nên đọc theo ba phần:

- `init`, `apply`, `loss_fn` là mô hình. Tham số là một list, mỗi lớp là một dict có `w` và `b`. `apply` chạy forward.
- `adam_init`, `adam` là optimizer. `m` là trung bình trượt của gradient, `v` là trung bình trượt của bình phương gradient, `t` là số bước. Mỗi `jax.tree.map` áp một công thức của Adam lên mọi leaf.
- `step` ghép hai phần trên lại và được bọc bằng `jit`.

```python
import jax
import jax.numpy as jnp


def init(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        {"w": jax.random.normal(k, (m, n)) / jnp.sqrt(m), "b": jnp.zeros(n)}
        for k, m, n in zip(keys, sizes[:-1], sizes[1:], strict=True)
    ]


def apply(params, x):
    for layer in params[:-1]:
        x = jnp.tanh(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def loss_fn(params, x, y):
    return jnp.mean((apply(params, x) - y) ** 2)


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": 0}


def adam(params, grads, state, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g**2, state["v"], grads)
    move = lambda p, m, v: p - lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + eps)
    return jax.tree.map(move, params, m, v), {"m": m, "v": v, "t": t}


@jax.jit
def step(params, state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    params, state = adam(params, grads, state)
    return params, state, loss


x = jnp.linspace(-1, 1, 64)[:, None]
y = jnp.sin(3 * x)
params = init(jax.random.key(0), [1, 32, 1])
state = adam_init(params)
for i in range(500):
    params, state, loss = step(params, state, x, y)
print("loss cuối dưới 0.001:", bool(loss < 1e-3), "| số bước Adam đã đếm:", int(state["t"]))
```

```text
loss cuối dưới 0.001: True | số bước Adam đã đếm: 500
```

Đáp án câu dự đoán đầu: trạng thái là một pytree bình thường, **đi vào và đi ra** ở mỗi bước. So từng dòng với PyTorch:

| PyTorch | JAX |
|---|---|
| `model(x)` | `apply(params, x)` |
| `loss.backward()` | `jax.value_and_grad(loss_fn)(params, x, y)` |
| `optimizer.zero_grad()` | không có, vì gradient không được cất ở đâu |
| `optimizer.step()` | `params, state = adam(params, grads, state)` |
| `model.train()` / `eval()` | tham số `train=True`, thường là static |
| `torch.save(model.state_dict())` | ghi pytree `params` ra file |

Dòng dễ quên nhất là gán lại: viết `step(params, state, x, y)` mà không gán thì chương trình chạy bình thường và mô hình không học gì.

## 2. Các thư viện lo phần nào

- **Optax:** optimizer. Đúng dạng của hàm `adam` ở trên: `init` cho trạng thái, `update` trả về mức cập nhật và trạng thái mới. Các bước như clip và Adam ghép lại bằng `optax.chain`.
- **Flax:** định nghĩa mô hình. Bản `linen` tách hẳn tham số ra (`model.init`, `model.apply`). Bản `nnx` mới hơn cho viết kiểu có trạng thái, gần với PyTorch.
- **Equinox:** mô hình **là** một pytree, nên truyền thẳng vào `grad` và `jit` được.
- **Orbax:** lưu và nạp checkpoint, kể cả khi tham số nằm rải trên nhiều máy.

Khi phỏng vấn, viết bằng JAX thuần như mục 1 là an toàn nhất.

## 3. Chia ra nhiều thiết bị

Ý tưởng: ta chỉ nói **mảng nào chia theo trục nào**, còn trình biên dịch tự chia phép tính và tự chèn việc trao đổi dữ liệu.

- `Mesh`: xếp các thiết bị thành lưới có tên trục, chẳng hạn trục `data` gồm 4 thiết bị.
- `PartitionSpec`, thường viết tắt là `P`: nói mỗi trục của mảng chia theo trục nào của lưới. `P("data")` nghĩa là cắt trục đầu của mảng thành 4 phần, mỗi thiết bị giữ một phần. `P()` nghĩa là không cắt, thiết bị nào cũng giữ một bản đầy đủ.
- `NamedSharding(mesh, P(...))`: ghép lưới và cách chia lại thành một **sharding**, tức mô tả đầy đủ phần nào của mảng nằm ở thiết bị nào. `jax.device_put(x, sharding)` đặt mảng `x` lên các thiết bị theo mô tả đó.

Có thể thử ngay trên laptop bằng cách bảo JAX coi CPU là 4 thiết bị:

```python
import jax

jax.config.update("jax_num_cpu_devices", 4)  # phải đặt trước mọi phép tính
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

mesh = Mesh(jax.devices(), ("data",))
x = jnp.arange(16.0).reshape(8, 2)
y = x.sum(axis=1)
w = jnp.zeros(2)


@jax.jit
def step(w, x, y):
    loss, grad = jax.value_and_grad(lambda w: jnp.mean((x @ w - y) ** 2))(w)
    return w - 0.001 * grad, loss


one_device, _ = step(w, x, y)

x_split = jax.device_put(x, NamedSharding(mesh, P("data")))  # mỗi thiết bị giữ 2 hàng
y_split = jax.device_put(y, NamedSharding(mesh, P("data")))
w_copy = jax.device_put(w, NamedSharding(mesh, P()))  # thiết bị nào cũng có đủ
print("phần x trên mỗi thiết bị:", x_split.addressable_shards[0].data.shape)
four_devices, _ = step(w_copy, x_split, y_split)
print("kết quả như một thiết bị:", jnp.allclose(one_device, four_devices))

program = step.lower(w_copy, x_split, y_split).compile().as_text()
print("có bước cộng gradient giữa các thiết bị:", "all-reduce" in program)
```

```text
phần x trên mỗi thiết bị: (2, 2)
kết quả như một thiết bị: True
có bước cộng gradient giữa các thiết bị: True
```

Hàm `step` không đổi một chữ. Đáp án câu dự đoán thứ hai: **trình biên dịch**. Nó thấy trung bình lấy trên trục đã chia, nên tự chèn `all-reduce`: mọi thiết bị góp phần của mình, cộng lại, rồi ai cũng nhận tổng.

Chia **tham số** cũng làm như vậy. Dùng lưới hai chiều có trục `data` và trục `model`, rồi chia ma trận trọng số theo `P(None, "model")`. `None` là không cắt trục đầu, `"model"` là cắt trục thứ hai theo trục `model` của lưới. Mỗi thiết bị khi đó chỉ giữ một số cột của ma trận. Cách chia này gọi là *tensor parallelism*. PyTorch cần viết lớp riêng cho việc này hoặc dùng `DTensor`, vốn có cùng ý tưởng.

## 4. Khi muốn tự viết phần trao đổi

`jax.shard_map(f, ...)` chạy `f` trên từng thiết bị, và mỗi thiết bị chỉ thấy **phần dữ liệu của mình**. Cần dữ liệu của thiết bị khác thì ta tự gọi hàm trao đổi bên trong `f`. `jax.lax.psum` cộng giá trị của mọi thiết bị, chính là all-reduce. `jax.lax.all_gather` gom các phần lại thành mảng đầy đủ. Cách này gần với DDP của PyTorch (bài [D4](../d-so-sanh/04-nhieu-gpu.md)): phải tự lo phần trao đổi, đổi lại biết chính xác thiết bị nào làm gì.

`jax.pmap` là cách cũ hơn. Tài liệu hiện tại khuyên chuyển sang `shard_map`. Nhiều code và bài viết cũ vẫn dùng `pmap`, nên cần đọc hiểu được: nó như `vmap`, nhưng mỗi phần tử của trục đầu chạy trên một thiết bị.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Tham số và trạng thái optimizer là pytree, đi vào và đi ra ở mỗi bước. Đừng quên gán lại.
    2. Một `jit` bọc cả bước: loss, gradient và cập nhật.
    3. Nhiều thiết bị: khai báo mảng chia theo trục nào, trình biên dịch tự chèn phần trao đổi dữ liệu.

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"JAX không có optimizer nên phải tự viết."** Có Optax. Nhưng tự viết Adam trong mười dòng là bài phỏng vấn hay gặp.
    - **"Muốn chạy nhiều GPU thì phải dùng `pmap`."** Cách hiện nay là `jit` với sharding, hoặc `shard_map`.
    - **"Chia dữ liệu ra 4 thiết bị thì nhanh gấp 4."** Còn tốn thời gian trao đổi. Batch trên mỗi thiết bị quá nhỏ thì phần trao đổi chiếm hết.

## 6. Câu hỏi phỏng vấn

??? question "So sánh huấn luyện nhiều GPU ở PyTorch DDP và JAX."
    DDP: mỗi GPU một tiến trình Python, mỗi tiến trình có bản mô hình riêng, hook trên gradient gọi all-reduce trong lúc backward. JAX trên một máy: một tiến trình điều khiển mọi GPU, chương trình viết như cho một thiết bị, trình biên dịch chia việc theo sharding. Với nhiều máy, JAX cũng chạy một tiến trình trên mỗi máy, và mọi tiến trình phải chạy cùng một chương trình.

??? question "Dropout trong bước huấn luyện JAX viết thế nào?"
    Truyền key vào `step`, và tạo key cho bước đó bằng `fold_in(key, step)` hoặc `split`. Trong mô hình, mỗi lớp Dropout cần key riêng. Lỗi hay gặp là dùng cùng một key ở mọi bước, khiến mask không bao giờ đổi.

??? question "Lưu checkpoint trong JAX cần lưu những gì?"
    `params`, trạng thái optimizer, số bước, random key, và trạng thái của bộ đọc dữ liệu nếu muốn tiếp tục đúng chỗ. Vì mọi trạng thái đều tường minh nên chỉ cần lưu một pytree. Ở PyTorch phải nhớ gom từ nhiều nơi: model, optimizer, scheduler, GradScaler, các bộ sinh số ngẫu nhiên.

## 7. Bài tập

1. **(Cơ bản)** Đổi vòng `for` 500 bước ở mục 1 thành `lax.scan`. Được gì, mất gì?

??? success "Lời giải"
    Trạng thái của `scan` là cặp `(params, state)`, output của mỗi bước là loss:

    ```text
    def body(carry, _):
        params, state, loss = step(*carry, x, y)
        return (params, state), loss

    (params, state), losses = jax.lax.scan(body, (params, state), None, length=500)
    ```

    Được: không quay về Python giữa các bước. Mất: không in, không lưu checkpoint ở giữa được dễ dàng. Thường dùng `scan` cho từng cụm 100 bước.

2. **(Trung bình)** Thêm gradient accumulation vào `step`: batch có shape `(k, b, ...)`, cộng gradient của `k` phần bằng `scan`.

??? success "Lời giải"
    ```python
    import jax
    import jax.numpy as jnp


    def accumulate(loss_fn, params, xs, ys):
        def body(total, batch):
            grads = jax.grad(loss_fn)(params, *batch)
            return jax.tree.map(jnp.add, total, grads), None

        zeros = jax.tree.map(jnp.zeros_like, params)
        total, _ = jax.lax.scan(body, zeros, (xs, ys))
        return jax.tree.map(lambda g: g / len(xs), total)


    loss = lambda w, x, y: jnp.mean((x * w - y) ** 2)
    print(accumulate(loss, 1.0, jnp.ones((4, 2)), jnp.zeros((4, 2))))  # 2.0
    ```

3. **(Khó)** Trong ví dụ ở mục 3, đổi sao cho `w` cũng bị chia ra hai nửa. Mỗi thiết bị cần trao đổi thêm gì khi tính `x @ w`?

??? success "Lời giải"
    Dùng `Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "model"))`, `x` chia theo `P("data", "model")`, `w` chia theo `P("model")`. Mỗi thiết bị tính tích của nửa cột mình có, rồi cộng các kết quả dọc trục `model` để ra `x @ w`. Vậy có thêm một all-reduce ở forward. Đây là tensor parallelism theo chiều input của lớp tuyến tính.
