# D2. Tìm lỗi

!!! abstract "Học xong bài này"
    - Nhận ra mười lỗi hay gặp chỉ bằng cách đọc code.
    - Có quy trình tìm nguồn gốc của `nan`.
    - Biết những lỗi nào không bao giờ báo, và cách tự bắt chúng.

    **Cần biết trước:** phần B và C.

    **Cách đọc:** mỗi tình huống là một đoạn code có lỗi. **Che phần trả lời**, tự tìm trong một phút, rồi mới mở. Nhiều buổi phỏng vấn có đúng dạng câu này.

## 1. Lỗi không báo gì

Lỗi có thông báo thì dễ. Đáng sợ là loại chương trình chạy, loss giảm, và kết quả kém.

### Tình huống 1

```python
import torch

torch.manual_seed(0)
x = torch.randn(100, 3)
target = x @ torch.tensor([1.0, 2.0, 3.0])
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    loss = ((model(x) - target) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print("loss đứng ở mức cao:", loss.item() > 5)
```

```text
loss đứng ở mức cao: True
```

??? success "Lỗi ở đâu"
    `model(x)` có shape `(100, 1)`, `target` có shape `(100,)`. Trừ nhau thành `(100, 100)`: mỗi dự đoán so với **mọi** target. Cách tốt nhất để giảm loss đó là đoán trung bình của target. Sửa: `model(x).squeeze(-1)`. Phòng ngừa: `assert pred.shape == target.shape`. `F.mse_loss` có cảnh báo khi hai shape khác nhau.

### Tình huống 2

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3), nn.Softmax(dim=-1))
x, target = torch.randn(8, 4), torch.randint(3, (8,))
loss = nn.functional.cross_entropy(model(x), target)
print(
    "loss thấp nhất có thể:",
    round(nn.functional.cross_entropy(torch.eye(3), torch.arange(3)).item(), 3),
)
```

```text
loss thấp nhất có thể: 0.551
```

??? success "Lỗi ở đâu"
    Softmax hai lần: một trong mô hình, một trong `cross_entropy`. Mô hình xuất ra xác suất, nên output tốt nhất có thể là 1 cho lớp đúng và 0 cho hai lớp kia. `torch.eye(3)` trong lệnh `print` chính là output lý tưởng đó, cho ba mẫu. Softmax thứ hai biến $(1,0,0)$ thành xác suất $\frac{e}{e+2}\approx0.576$ cho lớp đúng, chứ không phải 1. Vì vậy loss không bao giờ xuống dưới $-\ln\frac{e}{e+2}=0.551$, đúng con số in ra. Mô hình vẫn học, chỉ là chậm và kém. Sửa: bỏ `nn.Softmax`.

### Tình huống 3

```python
import jax
import jax.numpy as jnp


def dropout(key, x, rate=0.5):
    return jnp.where(jax.random.bernoulli(key, 1 - rate, x.shape), x / (1 - rate), 0.0)


key = jax.random.key(0)
h1 = dropout(key, jnp.ones(1000))
h2 = dropout(key, jnp.ones(1000))
print("hai lớp tắt đúng cùng vị trí:", bool((h1 == h2).all()))
```

```text
hai lớp tắt đúng cùng vị trí: True
```

??? success "Lỗi ở đâu"
    Dùng một key cho hai lớp. Sửa: `k1, k2 = jax.random.split(key)`. Lỗi cùng loại: dùng cùng một key ở mọi bước huấn luyện, khiến mask không bao giờ đổi. Dùng `fold_in(key, step)`.

### Tình huống 4

```python
import torch
from torch import nn

model = nn.Linear(2, 1)
before = model.weight.clone()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(10):
    loss = model(torch.ones(4, 2)).square().mean()
    loss.backward()
    optimizer.zero_grad()
    optimizer.step()
print("trọng số không đổi:", torch.equal(before, model.weight))
```

```text
trọng số không đổi: True
```

??? success "Lỗi ở đâu"
    `zero_grad()` nằm giữa `backward()` và `step()`, nên `step()` không còn gradient để dùng. Phòng ngừa: sau vài bước đầu, kiểm tra trọng số có đổi không.

### Tình huống 5

```python
import torch

torch.manual_seed(0)
w = torch.ones(3, requires_grad=True)
hidden = torch.zeros(3)
total = 0.0
for step in range(3):
    hidden = torch.tanh(hidden + w)
    loss = hidden.sum()
    total += loss.item()
loss = torch.tensor(total, requires_grad=True)
loss.backward()
print("gradient của w:", w.grad)
```

```text
gradient của w: None
```

??? success "Lỗi ở đâu"
    `.item()` biến tensor thành số Python, đồ thị đứt ở đó. `requires_grad=True` ở dòng sau chỉ làm `backward()` khỏi báo lỗi, chứ không nối lại. Sửa: `total = total + loss`. Ai đó thêm `requires_grad=True` vào loss để "sửa" lỗi *does not require grad* là dấu hiệu đáng ngờ khi review code.

## 2. Đi tìm `nan`

### Tình huống 6

```python
import torch

x = torch.tensor([0.0, 4.0], requires_grad=True)
y = torch.where(x > 0, x.sqrt(), 0.0)  # đã tránh sqrt(0)?
y.sum().backward()
print("giá trị:", y.detach(), "| gradient:", x.grad)
```

```text
giá trị: tensor([0., 2.]) | gradient: tensor([   nan, 0.2500])
```

??? success "Lỗi ở đâu"
    `where` chọn giá trị, nhưng **cả hai nhánh** đều đã được tính, và gradient đi về cả hai. Nhánh `sqrt` tại 0 nhận gradient 0 rồi nhân với đạo hàm vô cùng: $0\times\infty$ là `nan`. Phải làm input an toàn trước khi lấy căn:

    ```python
    import torch

    x = torch.tensor([0.0, 4.0], requires_grad=True)
    safe = torch.where(x > 0, x, 1.0)
    y = torch.where(x > 0, safe.sqrt(), 0.0)
    y.sum().backward()
    print(x.grad)  # tensor([0.0000, 0.2500])
    ```

    JAX có đúng vấn đề này với `jnp.where`.

**Quy trình khi thấy `nan`:**

1. **Bước đầu tiên hay sau một lúc?** Ngay bước đầu: dữ liệu có `nan`, hoặc một phép toán sai. Sau một lúc: thường là loss tăng vọt trước đó, nhìn lại chuẩn gradient.
2. **Forward hay backward?** Loss đã là `nan` thì tìm ở forward. Loss bình thường mà gradient là `nan` thì tìm phép có đạo hàm vô cùng hoặc không xác định tại 0: `sqrt`, `log`, phép chia. Độ dài vector (norm) tự viết cũng thuộc loại này, vì bên trong có căn bậc hai. `torch.linalg.norm` đã xử lý sẵn trường hợp đó, còn `jnp.linalg.norm` thì chưa.
3. **Tìm đúng phép:** `torch.autograd.set_detect_anomaly(True)` chỉ ra dòng forward tương ứng với backward bị `nan`. JAX có `jax.config.update("jax_debug_nans", True)`, dừng ngay ở phép đầu tiên sinh ra `nan`.
4. **Có dùng float16 không?** Thử lại với float32. Hết thì là tràn số.
5. **Mask của attention:** nếu một hàng toàn $-\infty$ thì softmax của hàng đó là `nan`, như đoạn code dưới. Hàng như vậy xuất hiện khi câu rỗng, hoặc khi padding nằm ở đầu câu: token đệm đầu tiên chỉ được nhìn chính nó, mà chính nó cũng bị che.

```python
import torch

print(torch.full((1, 3), -torch.inf).softmax(dim=-1))
```

```text
tensor([[nan, nan, nan]])
```

## 3. Lỗi có báo, nhưng khó đọc

### Tình huống 7

```python
import torch

x = torch.ones(3, requires_grad=True)
h = x.sigmoid()
h += 1
try:
    h.sum().backward()
except RuntimeError as error:
    print(str(error).split(": ", 1)[1].split(". Hint")[0])
```

```text
[torch.FloatTensor [3]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead
```

??? success "Lỗi ở đâu"
    `h += 1` là in-place, mà sigmoid giữ lại output. Đọc thông báo: *output 0 of Sigmoid* cho biết tensor nào, *version 1; expected version 0* cho biết nó bị sửa một lần. Sửa: `h = h + 1`. Xem bài [B3](../b-torch/03-in-place.md).

### Tình huống 8

```python
import jax
import jax.numpy as jnp


@jax.jit
def normalize(x):
    if jnp.linalg.norm(x) > 1:
        x = x / jnp.linalg.norm(x)
    return x


try:
    normalize(jnp.ones(4))
except jax.errors.TracerBoolConversionError as error:
    print(type(error).__name__)
```

```text
TracerBoolConversionError
```

??? success "Lỗi ở đâu"
    `if` dựa trên giá trị trong lúc trace (bài [C2](../c-jax/02-trace-jaxpr.md)). Sửa không cần rẽ nhánh: `return x / jnp.maximum(jnp.linalg.norm(x), 1.0)`. Khi `x` toàn 0, bản này vẫn trả về đúng 0. Nhưng nếu lấy gradient tại đó thì được `nan`, vì `jnp.linalg.norm` không có đạo hàm tại 0 (mục 2, bước 2 của quy trình).

## 4. Lỗi làm tốn bộ nhớ và thời gian

### Tình huống 9

```python
import torch
from torch import nn

model, history = nn.Linear(1000, 1000), []
for _ in range(3):
    loss = model(torch.ones(8, 1000)).mean()
    history.append(loss)
print("mỗi phần tử còn giữ đồ thị:", all(h.grad_fn is not None for h in history))
```

```text
mỗi phần tử còn giữ đồ thị: True
```

??? success "Lỗi ở đâu"
    Lưu `loss` kèm cả đồ thị của nó. Bộ nhớ tăng đều theo số bước. Sửa: `history.append(loss.detach())` hoặc `loss.item()`. Lỗi cùng loại: vòng đánh giá quên `no_grad()` rồi gom output vào list.

### Tình huống 10

```python
import jax

traces = 0


def loss(w, x):
    global traces
    traces += 1
    return (w * x) ** 2


for x in (1.0, 2.0, 3.0):
    jax.jit(jax.grad(lambda w: loss(w, x)))(1.0)
print("số lần biên dịch:", traces)
```

```text
số lần biên dịch: 3
```

??? success "Lỗi ở đâu"
    Mỗi vòng tạo `lambda` mới nên `jit` không bao giờ thấy lại hàm cũ. Sửa: `g = jax.jit(jax.grad(loss))` ở ngoài vòng lặp, rồi gọi `g(1.0, x)`. Dấu hiệu nhận ra: chương trình JAX chậm đều ở **mọi** bước, thay vì chỉ bước đầu.

## 5. Bốn phép thử nên chạy trước khi huấn luyện lâu

1. **Loss lúc đầu.** Mô hình chưa học gì thì chia xác suất gần đều cho $C$ lớp, mỗi lớp khoảng $1/C$. Cross-entropy khi đó là $-\ln(1/C)=\ln C$, chẳng hạn 10 lớp thì khoảng 2.3. Lệch nhiều là có gì đó sai ở lớp cuối hoặc ở loss.
2. **Học thuộc một batch.** Lấy 8 mẫu, huấn luyện tới khi loss về gần 0. Không được thì lỗi nằm ở code.
3. **Sửa input, xem output.** Sửa mẫu thứ hai trong batch thì output của mẫu đầu không được đổi. Sửa token tương lai thì token quá khứ không được đổi. Cách này bắt lỗi `reshape` nhầm trục và lỗi mask.
4. **So gradient với sai phân** cho mọi phép tự viết (bài [A4](../a-dao-ham/04-vjp-hay-gap.md)).

Phép thử thứ ba có một biến thể gọn dùng chính autograd: lấy gradient của output mẫu đầu theo cả batch input. Chỉ hàng đầu được khác 0.

```python
import torch

x = torch.randn(4, 6, requires_grad=True)
wrong = x.view(6, 4).transpose(0, 1).sum(dim=1)  # nhầm view với transpose
wrong[0].backward()
print("các mẫu ảnh hưởng tới output 0:", x.grad.abs().sum(dim=1).nonzero().flatten().tolist())
```

```text
các mẫu ảnh hưởng tới output 0: [0, 1, 2, 3]
```

Đáng lẽ chỉ có `[0]`.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Lỗi nguy hiểm nhất không báo gì: broadcast nhầm shape, softmax hai lần, trùng random key.
    2. `where` không chặn được `nan` trong gradient. Phải làm input an toàn trước.
    3. Trước khi chạy lâu: xem loss lúc đầu, học thuộc một batch, sửa input xem output.

## 6. Câu hỏi phỏng vấn

??? question "Mô hình cho kết quả khác nhau giữa hai lần chạy dù đã đặt seed. Vì sao?"
    Có ba nguyên nhân hay gặp. Một là phép tính trên GPU: một số phép cộng nhiều số theo thứ tự mỗi lần mỗi khác. Máy làm tròn sau mỗi lần cộng, nên đổi thứ tự thì lệch ở chữ số cuối, và sai lệch đó lớn dần qua huấn luyện. Hai là bộ sinh số không được đặt seed, như `np.random.default_rng()` trong worker của DataLoader. Ba là `torch.backends.cudnn.benchmark`: khi bật, PyTorch đo thử vài thuật toán tích chập rồi chọn cái nhanh nhất, nên hai lần chạy có thể chọn khác nhau. Để tránh, `torch.use_deterministic_algorithms(True)` ép mỗi phép dùng bản luôn cho cùng kết quả. Bản đó chậm hơn, và phép nào không có thì báo lỗi.

??? question "Đánh giá trên tập validation thì tốt, triển khai thì kém. Phía code thì kiểm tra gì?"
    Quên `model.eval()` ở một trong hai nơi. Tiền xử lý khác nhau. Padding hoặc batch size khác làm output đổi: thử batch 1 so với batch 32 trên cùng mẫu. Kiểu số khác nhau. Rồi mới tới chuyện dữ liệu thay đổi theo thời gian.

??? question "Đang chạy 8 GPU thì treo, không có lỗi. Đoán nguyên nhân."
    (Đọc sau bài [D4](04-nhieu-gpu.md).) Một tiến trình đi khác đường nên không gọi cùng all-reduce với các tiến trình kia: số batch không đều giữa các GPU, `if rank == 0:` bao cả một phép collective như all-reduce, tham số không được dùng ở một GPU, hoặc một tiến trình đã chết. Đặt `TORCH_DISTRIBUTED_DEBUG=DETAIL` và xem mỗi tiến trình đang dừng ở dòng nào.

## 7. Bài tập

1. **(Cơ bản)** Viết hàm `check_batch_independence(model, x)` dùng ý ở mục 5, trả về `True` nếu mỗi output chỉ phụ thuộc input cùng hàng.

??? success "Lời giải"
    Với mỗi `i`: lấy gradient của `model(x)[i].sum()` theo `x`, rồi kiểm tra các hàng khác `i` đều bằng 0. Mô hình có BatchNorm ở chế độ train sẽ trả `False`, và điều đó là đúng.

2. **(Trung bình)** Tình huống 1 nếu dùng `F.mse_loss` hoặc `F.l1_loss` thì có chạy không? Có cảnh báo không?

??? success "Lời giải"
    Chạy, kèm `UserWarning` nói rằng target size khác input size và kết quả có thể sai do broadcasting. Cảnh báo dễ trôi mất trong log, nên vẫn cần `assert`.

3. **(Khó)** Viết một đoạn code có lỗi âm thầm của riêng mình (không có trong bài), kèm phép thử bắt được nó. Đây là cách ôn hiệu quả nhất cho dạng câu hỏi này.

??? success "Lời giải"
    Vài gợi ý: `x.view` thay cho `x.transpose` khi tách head; lấy softmax theo nhầm trục; quên chia loss khi gradient accumulation; `clip_grad_norm_` trước `unscale_`; lấy trung bình loss trên cả token padding.
