# C1. Hàm thuần, pytree và random key

!!! abstract "Học xong bài này"
    - Biết hàm thuần là gì và vì sao JAX đòi hỏi điều đó.
    - Đọc và viết được code với pytree, kiểu dữ liệu chứa tham số trong JAX.
    - Dùng random key đúng cách, không vô tình rút trùng số.

    **Cần biết trước:** numpy, và [bài 0](../index.md).

    **Cách đọc:** đọc hết. Nếu mới chỉ dùng PyTorch, đây là bài làm quen với cách nghĩ khác.

!!! predict "Dự đoán trước khi đọc"
    1. `jax.jit(f)` nhận hàm `f` và trả về một bản đã biên dịch, chạy nhanh hơn. Giả sử trong `f` có dòng `print("chạy")`. Gọi bản đó 3 lần với cùng kiểu input thì chữ `chạy` in ra mấy lần?
    2. `key = jax.random.key(0)`, gọi `jax.random.normal(key)` hai lần. Hai số có khác nhau không?

## 1. Viết như numpy, nhưng mảng không sửa được

`jax.numpy` cố ý giống numpy, nên phần lớn code chuyển sang gần như nguyên vẹn. Khác biệt lớn đầu tiên: mảng JAX **không sửa được**.

```python
import jax.numpy as jnp

x = jnp.zeros(3)
try:
    x[0] = 1.0
except TypeError as error:
    print(str(error).split(".")[0])
y = x.at[0].set(1.0)  # tạo mảng mới
print("x:", x, "| y:", y)
```

```text
JAX arrays are immutable and do not support in-place item assignment
x: [0. 0. 0.] | y: [1. 0. 0.]
```

`x.at[i].set(v)`, `.add(v)`, `.max(v)` trả về mảng mới. Nghe có vẻ tốn, nhưng bên trong `jit`, nếu `x` không còn ai dùng thì XLA (chương trình dịch code JAX sang lệnh máy, bài [C3](03-jit.md)) thường ghi thẳng lên chỗ cũ.

Vì sao JAX không cho sửa tại chỗ? Để trả lời cần khái niệm sau.

## 2. Hàm thuần

Hàm **thuần** (*pure function*) thỏa hai điều:

1. Cùng input thì luôn cùng output. Không phụ thuộc biến bên ngoài, đồng hồ, hay bộ sinh số ngẫu nhiên ẩn.
2. Không làm gì khác ngoài trả kết quả. Không sửa input, không in, không ghi file. Những việc làm thêm như vậy gọi là *side effect*.

`x * 2 + 1` là hàm thuần. Một bước huấn luyện viết kiểu PyTorch thì không: nó sửa tham số tại chỗ, đọc `.grad`, đổi trạng thái của Dropout.

JAX cần hàm thuần vì cách `jax.jit` làm việc. Lần đầu gọi một hàm đã bọc `jit`, JAX **chạy thử hàm một lần** với vật thế chỗ cho input và ghi lại các phép tính. Các lần gọi sau chỉ dùng bản ghi, không chạy lại code Python. Những gì không phải phép tính trên input thì không có trong bản ghi. Đây cũng là câu trả lời cho mục 1: `x[0] = 1.0` sửa input, tức là một side effect, nên JAX không cho.

Hàm không bọc gì thì chạy từng phép một, như numpy.

Trong đoạn dưới, `@jax.jit` đặt trên `def f` tương đương với viết `f = jax.jit(f)` ngay sau khi định nghĩa `f`.

```python
import jax

calls = []


@jax.jit
def f(x):
    calls.append("chạy")  # side effect: sửa biến bên ngoài
    return x * factor


factor = 2.0
print(f(1.0), f(2.0), f(3.0), "| số lần chạy thân hàm:", len(calls))
factor = 100.0
print("sau khi đổi factor:", f(1.0))
```

```text
2.0 4.0 6.0 | số lần chạy thân hàm: 1
sau khi đổi factor: 2.0
```

Đáp án câu dự đoán đầu: **một lần**. Dòng cuối còn đáng sợ hơn: đổi `factor` mà kết quả không đổi, vì số 2.0 đã được chép vào bản ghi. Không có lỗi nào hiện ra.

Quy tắc rút ra: **mọi thứ có thể thay đổi phải đi vào qua tham số, và mọi thứ được đổi phải đi ra qua kết quả**. Một bước huấn luyện trong JAX vì vậy có dạng

```text
tham_số_mới, trạng_thái_mới, loss = step(tham_số, trạng_thái, batch)
```

## 3. Pytree: hộp chứa tham số

Mô hình có hàng trăm mảng, không thể truyền từng cái. JAX cho phép truyền cả một cấu trúc lồng nhau gồm dict, list, tuple, miễn là ở tận cùng là mảng. Cấu trúc như vậy gọi là **pytree**, các mảng tận cùng gọi là **leaf** (khác nghĩa với leaf của PyTorch).

```python
import jax
import jax.numpy as jnp

params = {"w": jnp.ones((2, 3)), "layers": [jnp.zeros(3), jnp.zeros(1)]}
print("shape: ", jax.tree.map(jnp.shape, params))
print("số leaf:", len(jax.tree.leaves(params)))
print("cấu trúc:", jax.tree.structure(params))


def loss(p):
    return (p["w"] ** 2).sum() + p["layers"][0].sum()


grads = jax.grad(loss)(params)  # gradient có cùng cấu trúc với tham số
params = jax.tree.map(lambda p, g: p - 0.1 * g, params, grads)
print(params["w"][0], params["layers"][0])
```

```text
shape:  {'layers': [(3,), (1,)], 'w': (2, 3)}
số leaf: 3
cấu trúc: PyTreeDef({'layers': [*, *], 'w': *})
[0.8 0.8 0.8] [-0.1 -0.1 -0.1]
```

Trong dòng `cấu trúc`, mỗi dấu `*` là chỗ của một leaf. JAX xếp các khóa của dict theo thứ tự chữ cái, nên `layers` in ra trước `w`.

`jax.tree.map` là công cụ dùng nhiều nhất. Đưa vào một pytree thì nó áp hàm lên từng leaf. Đưa vào hai pytree cùng cấu trúc, như `params` và `grads` ở trên, thì nó ghép các leaf cùng vị trí thành từng cặp `(p, g)` rồi áp hàm lên mỗi cặp. Nhờ vậy cả bước cập nhật SGD chỉ là một dòng.

Bên trong, mọi phép biến đổi của JAX đều làm cùng một việc: trải cây thành danh sách leaf, làm việc trên danh sách đó, rồi dựng lại cây. Vì vậy `grad`, `jit`, `vmap` nhận pytree ở mọi chỗ.

JAX chỉ biết mở dict, list, tuple và vài kiểu có sẵn. Truyền một object của lớp tự viết vào hàm đã `jit` thì báo lỗi, vì JAX không biết bên trong có những mảng nào. Muốn dùng được thì phải **đăng ký** lớp đó với JAX. Cách gọn nhất là viết lớp dưới dạng dataclass rồi gọi `jax.tree_util.register_dataclass`. Các thư viện mô hình như Flax và Equinox làm phần này giúp.

## 4. Random key

PyTorch và numpy có một bộ sinh số ngẫu nhiên **ẩn**: mỗi lần gọi `randn`, trạng thái bên trong đổi đi. Đó là side effect, nên JAX không dùng được. Trong JAX, ta tự giữ trạng thái đó và truyền vào hàm như một tham số. Trạng thái này gọi là **key**. Hàm `jax.random.split(key)` tạo ra hai key mới từ một key. Ở đoạn dưới, `sub` đem dùng ngay, còn `key` giữ lại để tách tiếp:

```python
import jax

key = jax.random.key(0)
print("dùng lại key:", jax.random.normal(key) == jax.random.normal(key))
key, sub = jax.random.split(key)
a = jax.random.normal(sub)
key, sub = jax.random.split(key)
b = jax.random.normal(sub)
print("tách key trước khi dùng:", a == b)
```

```text
dùng lại key: True
tách key trước khi dùng: False
```

Đáp án câu dự đoán thứ hai: hai số **giống hệt nhau**. `normal` là hàm thuần của `key`, nên cùng key thì cùng kết quả.

Quy tắc: **mỗi key chỉ dùng một lần**. Dùng xong thì bỏ, cần thêm thì `split`. Quên quy tắc này là lỗi âm thầm: mọi lớp Dropout dùng cùng một mask, hoặc hai lớp có trọng số khởi tạo y hệt.

Đổi lại sự phiền phức là ba lợi ích:

- Kết quả lặp lại được, kể cả khi đổi thứ tự các phép tính hay chạy trên nhiều máy.
- Dùng được với `vmap`, phép biến hàm cho một mẫu thành hàm cho cả batch (bài [C4](04-tu-viet-jax.md)): đưa vào một batch key thì được một batch mẫu ngẫu nhiên.
- Khi bỏ activation rồi tính lại để tiết kiệm bộ nhớ (*checkpointing*, bài [C5](05-grad.md)), Dropout cho lại đúng mask cũ mà không cần lưu gì thêm.

Trong vòng lặp dài, `jax.random.fold_in(key, step)` tạo key mới từ key gốc và số bước, khỏi phải mang key theo.

## 5. Vài mặc định làm người dùng numpy bất ngờ

```python
import jax.numpy as jnp
import numpy as np

print("numpy:", np.arange(3.0).dtype, "| jax:", jnp.arange(3.0).dtype)
print("chỉ số vượt quá:", jnp.arange(3)[10])
```

```text
numpy: float64 | jax: float32
chỉ số vượt quá: 2
```

- Mặc định là float32. Muốn float64 thì bật `jax.config.update("jax_enable_x64", True)` ngay đầu chương trình. Không bật thì `astype(jnp.float64)` vẫn cho float32, kèm một cảnh báo.
- Đọc quá giới hạn **không báo lỗi**. Chỉ số bị kéo về phần tử cuối. Ghi quá giới hạn thì bị bỏ qua. Lý do: trong `jit`, chương trình đã biên dịch chạy trên GPU không có chỗ nào để báo lỗi Python.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Với hàm đã bọc `jit`, JAX chạy thử một lần rồi dùng bản ghi. Vì vậy hàm phải thuần: mọi thứ đi vào qua tham số, đi ra qua kết quả.
    2. Tham số nằm trong pytree. `jax.tree.map` áp một hàm lên mọi leaf.
    3. Ngẫu nhiên đi theo key. Mỗi key dùng một lần, cần thêm thì `split`.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"JAX là numpy chạy trên GPU."** Đó chỉ là lớp ngoài. Phần chính là các phép biến đổi hàm: `grad`, `jit`, `vmap`.
    - **"Hàm có `print` thì JAX báo lỗi."** Không. Nó chạy, nhưng chỉ in lúc chạy thử. Muốn in giá trị thật mỗi lần thì dùng `jax.debug.print`.
    - **"Đặt seed một lần ở đầu chương trình là đủ."** Không có seed toàn cục trong JAX. Key phải được truyền tới nơi cần.

## 7. Câu hỏi phỏng vấn

??? question "Vì sao JAX bắt hàm phải thuần?"
    Vì các phép biến đổi làm việc trên bản ghi của hàm, không phải trên chính hàm. Bản ghi được tạo một lần và dùng nhiều lần. Nếu hàm phụ thuộc trạng thái bên ngoài thì bản ghi đóng cứng giá trị cũ. Nếu hàm có side effect thì nó chỉ xảy ra lúc ghi. Hàm thuần còn cho phép gọi lại, đổi thứ tự, chạy song song một cách an toàn.

??? question "BatchNorm có trạng thái. Trong JAX viết thế nào?"
    Trạng thái (running mean và running variance) đi vào qua tham số và đi ra qua kết quả: `y, new_stats = batch_norm(params, stats, x, train)`. Hàm loss khi đó trả về cặp `(loss, new_stats)`. Lấy gradient bằng `jax.value_and_grad(loss, has_aux=True)`: `has_aux=True` báo rằng chỉ phần tử đầu của cặp là loss, phần tử sau chỉ được trả kèm. Đây là lý do nhiều mô hình JAX chuộng LayerNorm hoặc GroupNorm, vốn không có trạng thái.

??? question "Hai worker cùng dùng `key(0)` để xáo dữ liệu thì sao? Sửa thế nào?"
    Cả hai rút cùng một thứ tự, nên thấy dữ liệu trùng nhau. Dùng `fold_in(key, worker_id)` để mỗi worker có key riêng mà vẫn lặp lại được.

## 8. Bài tập

1. **(Cơ bản)** Viết `init(key, sizes)` trả về pytree tham số của MLP với các cỡ lớp cho trước, mỗi lớp dùng key riêng.

??? success "Lời giải"
    ```python
    import jax
    import jax.numpy as jnp


    def init(key, sizes):
        keys = jax.random.split(key, len(sizes) - 1)
        return [
            {"w": jax.random.normal(k, (m, n)) / jnp.sqrt(m), "b": jnp.zeros(n)}
            for k, m, n in zip(keys, sizes[:-1], sizes[1:], strict=True)
        ]


    print(jax.tree.map(jnp.shape, init(jax.random.key(0), [4, 8, 2])))
    ```

2. **(Trung bình)** Tính chuẩn toàn cục của một pytree gradient, rồi viết hàm clip theo chuẩn đó.

??? success "Lời giải"
    ```python
    import jax
    import jax.numpy as jnp


    def clip(grads, limit):
        norm = jnp.sqrt(sum((g**2).sum() for g in jax.tree.leaves(grads)))
        scale = jnp.minimum(1.0, limit / (norm + 1e-6))
        return jax.tree.map(lambda g: g * scale, grads), norm


    print(clip({"a": jnp.array(3.0), "b": jnp.array(4.0)}, 1.0))
    ```

3. **(Khó)** Hàm sau có thuần không, và chuyện gì xảy ra khi bọc `jit`: `def f(x, cache=[]): cache.append(x); return x + len(cache)`.

??? success "Lời giải"
    Không thuần: list mặc định sống qua các lần gọi. Bọc `jit` thì thân hàm chỉ chạy lúc trace, nên `len(cache)` bị đóng cứng ở giá trị của lần đó. Tệ hơn, `cache` giữ lại một tracer, và dùng nó sau này sẽ gây `UnexpectedTracerError`, còn gọi là *leaked tracer*.
