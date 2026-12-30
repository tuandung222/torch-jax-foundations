# B5. Module, optimizer và vòng huấn luyện

!!! abstract "Học xong bài này"
    - Biết `nn.Module` tìm ra tham số bằng cách nào, và khi nào nó bỏ sót.
    - Viết đúng vòng huấn luyện, giải thích được từng dòng và thứ tự của chúng.
    - Hiểu Adam, AdamW, clip gradient, gradient accumulation, mixed precision qua con số nhỏ.

    **Cần biết trước:** bài [B2](02-do-thi-autograd.md), [B3](03-in-place.md).

    **Cách đọc:** đọc hết, mỗi mục ngắn và tách rời nhau. Mục 6 cần khi hỏi về huấn luyện trên GPU.

!!! predict "Dự đoán trước khi đọc"
    1. Trong `__init__`, viết `self.layers = [nn.Linear(2, 2)]`. Optimizer có thấy tham số của lớp đó không?
    2. Tham số $w=10$, gradient $1$, learning rate $0.1$, weight decay $0.1$. Sau một bước, Adam và AdamW cho $w$ bằng nhau không?

## 1. `nn.Module` tìm tham số bằng cách nào

Khi viết `self.w = nn.Parameter(...)`, Python gọi hàm `__setattr__` của `Module`. Hàm này nhìn **kiểu** của giá trị được gán rồi cất vào đúng sổ:

| Gán vào `self` | Cất ở đâu | Optimizer thấy? | Có trong `state_dict`? |
|---|---|---|---|
| `nn.Parameter` | sổ tham số | có | có |
| `nn.Module` con | sổ module con, rồi tìm tiếp bên trong | có | có |
| `register_buffer(...)` | sổ buffer | không | có |
| tensor thường, `list`, `dict` | thuộc tính bình thường | **không** | **không** |

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.register_buffer("mask", torch.ones(2))
        self.offset = torch.zeros(1)  # tensor thường
        self.hidden = [nn.Linear(2, 2)]  # list thường
        self.found = nn.ModuleList([nn.Linear(2, 2)])


print("tham số:   ", [name for name, _ in Model().named_parameters()])
print("state_dict:", list(Model().state_dict()))
```

```text
tham số:    ['scale', 'found.0.weight', 'found.0.bias']
state_dict: ['scale', 'mask', 'found.0.weight', 'found.0.bias']
```

Đáp án câu dự đoán đầu: **không thấy**. Lớp trong list thường không được huấn luyện, không được lưu, và không chuyển sang GPU khi gọi `model.to("cuda")`. Dùng `nn.ModuleList` hoặc `nn.ModuleDict`.

**Buffer** là trạng thái không học bằng gradient nhưng phải đi cùng mô hình: running mean của BatchNorm, causal mask, bảng RoPE. Đăng ký làm buffer thì nó theo mô hình sang GPU và được lưu. Không muốn lưu thì thêm `persistent=False`.

## 2. Vòng huấn luyện, từng dòng một

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
x = torch.linspace(-1, 1, 20)[:, None]
y = 3 * x + 1

model.train()
for step in range(200):
    loss = nn.functional.mse_loss(model(x), y)  # 1. forward, dựng đồ thị
    optimizer.zero_grad()  # 2. xóa gradient của bước trước
    loss.backward()  # 3. tính gradient, cộng vào .grad
    optimizer.step()  # 4. sửa tham số tại chỗ

model.eval()
with torch.no_grad():
    print([round(p.item(), 3) for p in model.parameters()])
```

```text
[3.0, 1.0]
```

`zero_grad()` đặt ở đâu cũng được, miễn là nằm giữa `step()` của bước trước và `backward()` của bước này. Lỗi hay gặp là đặt **giữa** `backward()` và `step()`: gradient bị xóa trước khi dùng, mô hình không học gì và không có lỗi nào hiện ra.

`train()` và `eval()` chỉ đổi một cờ `self.training`. Hai lớp hay dùng tới cờ này:

- **Dropout:** lúc train, tắt ngẫu nhiên một phần rồi nhân phần còn lại với $\frac{1}{1-p}$ để giá trị trung bình giữ nguyên. Lúc eval, không làm gì.
- **BatchNorm:** lúc train, chuẩn hóa bằng trung bình của **batch hiện tại** và cập nhật một *running mean*, tức trung bình gộp dần qua các batch. Lúc eval, dùng running mean đó.

LayerNorm không phụ thuộc cờ này, vì nó chuẩn hóa **trong từng mẫu**. Lấy một mẫu là vector $(1,2,3)$:

- Trung bình là $2$. Phương sai là $\frac{1+0+1}{3}=0.667$ (chia cho $n$, không phải $n-1$).
- Trừ trung bình rồi chia cho độ lệch chuẩn: $\frac{x-2}{\sqrt{0.667+\varepsilon}}=(-1.22,\,0,\,1.22)$.
- Nhân với một hệ số rồi cộng một độ lệch, cả hai đều học được.

$\varepsilon$ là một số rất nhỏ, mặc định $10^{-5}$, đặt **trong** căn. Nhờ có nó, vector có mọi phần tử bằng nhau (phương sai bằng 0) không gây chia cho 0.

## 3. Adam và AdamW, bằng một con số

SGD bước theo $-\text{lr}\times g$. Tham số nào gradient lớn thì bước lớn. **Adam** chuẩn hóa điều đó: nó giữ running mean của $g$ (gọi là $m$) và của $g^2$ (gọi là $v$):

$$
m\leftarrow\beta_1m+(1-\beta_1)g,\qquad v\leftarrow\beta_2v+(1-\beta_2)g^2,
$$

với mặc định $\beta_1=0.9$, $\beta_2=0.999$. Rồi bước theo

$$
-\text{lr}\;\frac{\hat m}{\sqrt{\hat v}+\varepsilon}.
$$

Dấu mũ trên $m$ và $v$ là phần sửa cho những bước đầu. $m$ và $v$ khởi đầu từ 0, nên với $g=1$, sau bước đầu chỉ có $m=0.1$ và $v=0.001$, nhỏ hơn giá trị đúng (là 1) rất nhiều. **Bias correction** sửa bằng cách chia cho $1-\beta^t$, với $t$ là số thứ tự của bước. Ở bước đầu, $\hat m=0.1/(1-0.9)=1$ và $\hat v=0.001/(1-0.999)=1$.

Thay $g=1$ bằng số khác thì sau bước đầu vẫn có $\hat m=g$ và $\hat v=g^2$, nên $\hat m/\sqrt{\hat v}$ luôn là $1$ hoặc $-1$. Vậy bước đầu tiên có độ lớn gần đúng bằng lr, dù gradient là $0.001$ hay $1000$ (miễn là $|g|$ lớn hơn nhiều so với $\varepsilon=10^{-8}$).

**AdamW** khác ở chỗ đặt weight decay. Lấy $w=10$, $g=1$, lr $=0.1$, weight decay $=0.1$:

- **Adam** cộng $0.1\times w=1$ vào gradient, nên gradient từ $1$ thành $2$. Rồi chuẩn hóa: $2/\sqrt{2^2}=1$. Bước $0.1$, còn $w=9.9$. Nếu không có weight decay thì gradient là $1$, chuẩn hóa xong cũng bằng $1$, và $w$ cũng về đúng $9.9$. Vậy ở bước này weight decay **không có tác dụng gì**.
- **AdamW** để riêng: trước hết $w\leftarrow w-0.1\times0.1\times10=9.9$, rồi mới bước Adam $0.1$, còn $w=9.8$.

Vậy câu dự đoán thứ hai có đáp án là **không bằng nhau**. Kiểm tra lại bằng code:

```python
import torch

for name in ("Adam", "AdamW"):
    w = torch.nn.Parameter(torch.tensor([10.0]))
    optimizer = getattr(torch.optim, name)([w], lr=0.1, weight_decay=0.1)
    w.grad = torch.tensor([1.0])
    optimizer.step()
    print(name, round(w.item(), 4), "| trạng thái:", sorted(optimizer.state[w]))
```

```text
Adam 9.9 | trạng thái: ['exp_avg', 'exp_avg_sq', 'step']
AdamW 9.8 | trạng thái: ['exp_avg', 'exp_avg_sq', 'step']
```

Dòng in ra còn cho thấy Adam giữ thêm hai mảng cỡ bằng tham số (`exp_avg` và `exp_avg_sq`). Với float32, huấn luyện bằng Adam cần cho mỗi tham số: 4 byte trọng số, 4 byte gradient, 8 byte trạng thái, tổng 16 byte. Mô hình 7 tỉ tham số cần khoảng 112 GB, **chưa kể activation**.

Khi lưu để huấn luyện tiếp thì phải lưu cả `optimizer.state_dict()`. Quên thì $m$ và $v$ về 0, loss thường nhảy lên.

## 4. Clip gradient

Clip theo chuẩn: coi gradient của **mọi** tham số là một vector dài. Dài quá $c$ thì co cả vector lại còn $c$, giữ nguyên hướng.

Gradient $(3,4)$ có độ dài 5. Clip với $c=1$ thì nhân tất cả với $\frac15$, còn $(0.6,0.8)$. `torch.nn.utils.clip_grad_norm_` làm việc này và **trả về độ dài trước khi clip**, một con số rất đáng ghi log. Đặt nó giữa `backward()` và `step()`.

## 5. Gradient accumulation

Muốn batch 64 mà bộ nhớ chỉ đủ 16: chạy forward và backward 4 lần, mỗi lần 16 mẫu, rồi mới `step()`. Gradient của 4 lần tự cộng dồn trong `.grad`.

Có một chỗ phải sửa. `mse_loss` lấy trung bình trên 16 mẫu của từng phần. Cộng bốn trung bình như vậy thì lớn gấp 4 lần trung bình trên cả 64 mẫu. Vì vậy phải chia loss cho 4:

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Linear(3, 1).double()
x, y = torch.randn(64, 3, dtype=torch.float64), torch.randn(64, 1, dtype=torch.float64)


def gradient(chunks):
    model.zero_grad()
    for bx, by in zip(x.chunk(chunks), y.chunk(chunks), strict=True):
        loss = nn.functional.mse_loss(model(bx), by) / chunks  # nhớ chia
        loss.backward()
    return model.weight.grad.clone()


print("giống batch lớn:", torch.allclose(gradient(1), gradient(4)))
```

```text
giống batch lớn: True
```

Chia cho 4 chỉ đúng khi bốn phần có số mẫu bằng nhau. Với mô hình ngôn ngữ, mỗi phần có số token thật khác nhau (do padding), nên phải lấy tổng loss rồi chia cho tổng số token của cả bốn phần.

## 6. Mixed precision

float16 và bfloat16 đều dùng 2 byte, bằng nửa float32. Chúng chia 16 bit theo hai cách:

| | Số lớn nhất | Số nhỏ cỡ $10^{-8}$ | Độ chính xác |
|---|---|---|---|
| float16 | 65504 | thành 0 | khoảng 3 chữ số |
| bfloat16 | cỡ $10^{38}$, như float32 | giữ được | khoảng 2 chữ số |

```python
import torch

for value in (70000.0, 1e-8, 2049.0):
    x = torch.tensor(value)
    print(value, "-> float16:", x.half().item(), "| bfloat16:", x.bfloat16().item())
```

```text
70000.0 -> float16: inf | bfloat16: 70144.0
1e-08 -> float16: 0.0 | bfloat16: 1.0011717677116394e-08
2049.0 -> float16: 2048.0 | bfloat16: 2048.0
```

Đọc từng dòng. 70000 vượt quá 65504 nên float16 thành `inf`, còn bfloat16 giữ được độ lớn nhưng làm tròn thành 70144. $10^{-8}$ quá nhỏ với float16 nên thành 0. Với 2049 thì cả hai đều không đủ chữ số, nên làm tròn thành 2048.

**Vấn đề của float16:** gradient thường rất nhỏ, nên nhiều phần tử bị làm tròn thành 0. **`GradScaler`** sửa bằng cách nhân loss với một số lớn (khởi đầu 65536) trước khi backward. Theo chain rule, mọi gradient cũng lớn lên chừng đó lần và thoát khỏi vùng bị làm tròn về 0. Trước `step()` thì chia lại. Nếu thấy `inf` hoặc `nan`, nó **bỏ qua** bước đó và giảm hệ số một nửa.

bfloat16 có khoảng giá trị như float32 nên **không cần** `GradScaler`. Đây là lý do huấn luyện mô hình lớn hiện nay hay dùng bfloat16.

`torch.autocast` chọn kiểu số cho từng phép: phép nhân ma trận chạy ở 16 bit, những phép nhạy với sai số như nhiều hàm loss được giữ ở float32. Trọng số vẫn lưu ở float32, vì một cập nhật nhỏ cỡ $10^{-4}$ cộng vào số cỡ 1 trong bfloat16 sẽ bị làm tròn mất.

Đoạn dưới cho thấy thứ tự đúng khi dùng cả `autocast`, `GradScaler` và clip. Để chạy được trên CPU, nó dùng bfloat16, còn `scaler` được tắt khi máy không có GPU (tham số `enabled`). Khi tắt, các lệnh của `scaler` vẫn gọi được nhưng không nhân chia gì, và `scaler.step(optimizer)` chỉ là `optimizer.step()`. Muốn chạy trên GPU với float16 thì chuyển `model`, `x`, `y` sang GPU, rồi đổi thành `torch.autocast("cuda", dtype=torch.float16)`. Thứ tự các dòng giữ nguyên.

```python
import torch
from torch import nn

model = nn.Linear(4, 1)
optimizer = torch.optim.AdamW(model.parameters())
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
x, y = torch.randn(8, 4), torch.randn(8, 1)

with torch.autocast("cpu", dtype=torch.bfloat16):  # chỉ bọc forward và loss
    loss = nn.functional.mse_loss(model(x), y)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)  # chia lại TRƯỚC khi clip
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()
```

Quên `unscale_` thì ngưỡng clip 1.0 được so với gradient đã phóng to 65536 lần, nên bước nào cũng bị clip rất mạnh.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. `Module` chỉ nhận ra `Parameter`, `Module` con và buffer đã đăng ký. List thường thì không.
    2. Thứ tự: forward, `zero_grad`, `backward`, (`unscale_`, clip), `step`. `eval()` và `no_grad()` là hai việc riêng.
    3. AdamW tách weight decay ra khỏi phần chuẩn hóa. Adam tốn thêm hai mảng cỡ bằng tham số.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Adam tự chỉnh learning rate nên không cần warmup."** Những bước đầu $v$ được ước lượng từ rất ít mẫu nên dao động mạnh. Warmup giúp qua giai đoạn đó.
    - **"L2 regularization và weight decay là một."** Với SGD **không momentum** thì như nhau (sau khi đổi hệ số). Có momentum, hoặc dùng Adam như ví dụ trên, thì khác.
    - **"Mixed precision là đổi cả mô hình sang 16 bit."** `autocast` giữ trọng số ở float32. `model.half()` mới là đổi hết.

## 8. Câu hỏi phỏng vấn

??? question "Loss không giảm. Kiểm tra gì trước?"
    Đi từ rẻ tới đắt. (1) Thử cho mô hình học thuộc một batch duy nhất: không thuộc nổi thì lỗi ở code, không phải ở dữ liệu. (2) `.grad` có `None` hay toàn 0 không. (3) Tham số có thật sự đổi sau `step()` không, và optimizer có đang giữ đúng `model.parameters()` không. (4) Loss ban đầu có hợp lý không: phân loại 10 lớp thì phải gần $\ln10\approx2.3$. (5) Shape của output và target, softmax hai lần. (6) Rồi mới tới learning rate.

??? question "Vì sao phải tạo optimizer sau khi `model.to(device)`?"
    Với `.to()` của Module, PyTorch thường thay `param.data` tại chỗ nên đối tượng `Parameter` giữ nguyên, và optimizer cũ vẫn đúng. Nhưng tài liệu không bảo đảm cho mọi trường hợp, và các cách bọc như FSDP có thay tham số thật. Tạo optimizer sau cùng thì luôn an toàn. Khi nạp lại trạng thái, `optimizer.load_state_dict` tự chuyển trạng thái về thiết bị của tham số.

??? question "Huấn luyện mô hình 7B cần bao nhiêu bộ nhớ, không tính activation?"
    Với float32 và Adam: 16 byte mỗi tham số, khoảng 112 GB. `autocast` không đổi con số này, vì trọng số và gradient của nó vẫn là float32; cái nó giảm là activation. Muốn giảm tiếp thì dùng optimizer 8-bit, chia trạng thái qua nhiều GPU (ZeRO, FSDP), hoặc chỉ học một phần nhỏ (LoRA). Phép nhẩm này hay được hỏi.

## 9. Bài tập

1. **(Cơ bản)** Tự viết `SGD` có momentum: $u\leftarrow\mu u+g$, $w\leftarrow w-\text{lr}\,u$. So với `torch.optim.SGD` sau 10 bước.

??? success "Lời giải"
    Giữ một dict `u` cho từng tham số. Bước đầu $u=g$. Cập nhật trong `torch.no_grad()`, dùng phép in-place để vẫn là tensor cũ. Kata `kata_06_adam` ở bài [E2](../e-phong-van/02-bai-code.md) làm việc tương tự với AdamW.

2. **(Trung bình)** Tham số `p` bị `requires_grad=True` nhưng không dùng trong forward. Với `zero_grad(set_to_none=False)` và AdamW, `p` có đổi không? Còn với mặc định?

??? success "Lời giải"
    Mặc định: `.grad` là `None`, optimizer bỏ qua, `p` không đổi. Với `set_to_none=False`: nếu `p` đã từng có gradient thì `.grad` là số 0, optimizer vẫn chạy, nên weight decay làm `p` co dần và momentum cũ vẫn đẩy nó. Nếu `p` chưa từng có gradient thì `.grad` vẫn là `None`.

3. **(Khó)** Vì sao mô hình ngôn ngữ thường không áp weight decay cho bias và tham số của LayerNorm? Viết code chia nhóm tham số.

??? success "Lời giải"
    Đó là các tham số một chiều, dùng để dịch và co giãn. Kéo chúng về 0 không giúp giảm overfitting mà có thể cản việc chuẩn hóa. Đây là thói quen dựa trên thực nghiệm, không phải định lý.

    ```python
    from torch import nn, optim

    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    )
    print(len(decay), len(no_decay))  # 1 3
    ```
