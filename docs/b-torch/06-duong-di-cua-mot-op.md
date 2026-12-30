# B6. Đường đi của một phép tính

!!! abstract "Học xong bài này"
    - Kể được chuyện gì xảy ra giữa dòng Python `a * b` và phép nhân thật trong máy.
    - Hiểu dispatcher, và vì sao autograd, autocast, `vmap` ghép được với nhau.
    - Giải thích được vì sao đo thời gian GPU hay sai, và vì sao `nvidia-smi` báo nhiều hơn thực dùng.

    **Cần biết trước:** bài [B2](02-do-thi-autograd.md).

    **Cách đọc:** mục 1 đến 3 là phần chính cho mọi vị trí. Mục 4 và 5 cần cho vị trí huấn luyện hoặc hạ tầng.

!!! predict "Dự đoán trước khi đọc"
    1. Vòng lặp Python cộng 1 triệu lần một tensor có 1 phần tử thì chậm. Thời gian đi đâu, phép cộng hay chỗ khác?
    2. `t0 = time.time(); y = x @ x; print(time.time() - t0)` trên GPU với ma trận rất lớn in ra vài chục micro giây. Vì sao?

## 1. Một cái tên, nhiều cách làm

`a * b` có thể nghĩa là: nhân trên CPU, nhân trên GPU, nhân ma trận thưa, nhân có ghi đồ thị, nhân cho cả batch bên trong `vmap` (bài [C4](../c-jax/04-tu-viet-jax.md)). PyTorch cần chọn đúng cách mỗi lần gọi.

Cách làm là một **bảng tra**, giống một bảng pandas có index gồm hai cột: tên phép, và một *khóa* cho biết đang cần cách làm nào. Tra hai thứ đó thì ra hàm cần chạy. Tên phép có tiền tố `aten::`, vì ATen là thư viện C++ chứa mọi phép tính của PyTorch. `mul` là nhân từng phần tử, `mm` là nhân ma trận.

| Phép | Khóa | Hàm C++ sẽ chạy |
|---|---|---|
| `aten::mul` | `CPU` | nhân trên CPU |
| `aten::mul` | `CUDA` | nhân trên GPU |
| `aten::mul` | `AutogradCPU` | tạo nút `MulBackward0`, giữ input, rồi **gọi tiếp** khóa sau |
| `aten::mm` | `AutocastCPU` | đổi input sang 16 bit, rồi gọi tiếp khóa sau |

Ba tên gọi cần nhớ:

- Phần tra bảng gọi là **dispatcher**.
- Khóa gọi là **dispatch key**.
- Hàm C++ thật sự làm một phép trên một loại thiết bị gọi là **kernel**.

Không phải cặp nào cũng có hàm riêng. Chẳng hạn bảng không có dòng nào cho `aten::mul` với `AutocastCPU`. Gặp cặp như vậy, dispatcher bỏ qua khóa đó và đi tiếp (*fallthrough*). Vì vậy dưới autocast, `a @ b` ra 16 bit, còn `a * b` giữ nguyên kiểu số.

## 2. Một phép tính đi qua nhiều khóa

Mỗi tensor mang theo một **tập khóa**. Khi gọi một phép, dispatcher làm như sau:

1. Gộp tập khóa của các input.
2. Chọn khóa có **ưu tiên cao nhất** và chạy hàm tương ứng.
3. Hàm đó làm phần việc của mình, bỏ khóa của mình ra khỏi tập, rồi gọi lại dispatcher để chạy khóa kế tiếp.

Cứ vậy cho tới khóa cuối cùng, nơi phép tính thật sự được làm. Phần còn lại của bài gọi mỗi chặng như vậy là một *lớp*. Đây không phải lớp của mạng neural.

```python
import torch

x = torch.ones(1, requires_grad=True)
print("bình thường:   ", torch._C._dispatch_keys(x))
with torch.inference_mode():
    print("inference_mode:", torch._C._dispatch_keys(torch.ones(1)))
```

```text
bình thường:    DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
inference_mode: DispatchKeySet(CPU, AutocastCPU)
```

(`torch._C._dispatch_keys` là hàm nội bộ, chỉ dùng để xem.) Danh sách in từ ưu tiên thấp tới cao, nên phải đọc từ phải sang:

1. `AutocastCPU`: nếu đang trong `autocast` thì đổi kiểu số. Không thì bỏ qua.
2. `AutogradCPU`: tạo nút, giữ giá trị.
3. `ADInplaceOrView`: tăng version counter, ghi lại quan hệ view (bài B3).
4. `CPU`: tính.

Dòng thứ hai cho thấy `inference_mode` nhanh hơn nhờ đâu: tensor tạo ra trong đó **không mang** khóa autograd, nên hai lớp giữa biến mất.

Thứ tự này có ý nghĩa. Autocast đứng trước autograd, nên việc đổi kiểu số cũng được ghi vào đồ thị, và gradient trả về đúng kiểu số ban đầu.

Đây cũng là lời giải cho câu dự đoán đầu. Mỗi lần gọi phải đi qua Python, tra bảng vài lần, tạo tensor kết quả, có thể tạo nút. Với tensor một phần tử, tất cả chỗ đó đắt hơn phép cộng rất nhiều lần. Với ma trận lớn thì ngược lại, phần phụ không đáng kể. Vì vậy quy tắc là **ít phép, mỗi phép làm nhiều việc**.

## 3. Ghi lại các phép ATen được gọi

`TorchDispatchMode` cho phép chen một hàm Python vào gần cuối đường đi: sau autocast và autograd, ngay trước khi phép được tính thật. Nhờ vậy ta thấy mọi phép ATen thật sự chạy.

Trong khối `with`, mỗi khi sắp chạy một phép, PyTorch gọi `__torch_dispatch__` thay cho phép đó. `func` là phép sắp chạy, `args` là các input của nó. Hàm dưới đây ghi lại tên phép, rồi gọi `func(*args, ...)` để phép vẫn chạy như bình thường:

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Logger(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.__name__.split(".")[0])
        return func(*args, **(kwargs or {}))


x, w = torch.ones(2, 3), torch.ones(4, 3, requires_grad=True)
with Logger() as log:
    log.names = []
    loss = torch.nn.functional.linear(x, w).relu().sum()
    print("forward: ", log.names)
    log.names = []
    loss.backward()
    print("backward:", log.names)
```

```text
forward:  ['t', 'mm', 'relu', 'detach', 'sum']
backward: ['ones_like', 'expand', 'detach', 'threshold_backward', 't', 'mm', 't', 't', 'detach']
```

Ba điều thấy được:

- `linear` không có trong danh sách. Nó được tách thành `t` (chuyển vị) và `mm` (nhân ma trận) trước khi tới đây. Những phép như vậy gọi là **composite**: chúng không cần công thức gradient riêng, autograd lấy đạo hàm qua các phép con.
- Backward cũng chỉ là các phép ATen bình thường. `ones_like` tạo gradient bằng 1 ở loss, `expand` là backward của `sum`, `threshold_backward` là backward của ReLU. `mm` là backward của phép nhân ma trận: `linear` tính $Y=XW^\top$, nên gradient theo $W$ là $\bar W=\bar Y^\top X$ (cách suy ra ở bài [A4](../a-dao-ham/04-vjp-hay-gap.md)). Các `t` đứng quanh nó chỉ là chuyển vị.
- `detach` xuất hiện là do PyTorch bọc giá trị được giữ lại. Riêng `detach` cuối cùng là lúc `AccumulateGrad` cất gradient vào `.grad`.

Công cụ đếm FLOP (`torch.utils.flop_counter`), chế độ `FakeTensor` của `torch.compile`, và nhiều công cụ dò lỗi đều dựng trên cơ chế này.

**Thiết bị `meta`** là một khóa hay khác: tensor có shape và kiểu số nhưng **không có dữ liệu**. Nó cho phép dựng mô hình 70 tỉ tham số mà không tốn bộ nhớ, để tính trước shape hoặc nạp trọng số từng phần.

```python
import torch

with torch.device("meta"):
    layer = torch.nn.Linear(100_000, 100_000)
print(
    sum(p.numel() for p in layer.parameters()), layer(torch.ones(2, 100_000, device="meta")).shape
)
```

```text
10000100000 torch.Size([2, 100000])
```

## 4. GPU chạy không đồng bộ

Khi gọi một phép trên GPU, CPU chỉ **xếp việc vào hàng đợi** rồi đi tiếp ngay, không đợi GPU làm xong. Giống như gửi một câu SQL lên cụm máy rồi làm việc khác trong lúc chờ. Nhờ vậy CPU chuẩn bị các phép sau trong lúc GPU đang bận.

Đó là đáp án câu dự đoán thứ hai: con số đo được là thời gian **xếp việc**, không phải thời gian tính. Cách đo đúng:

```python
import time

import torch


def measure(run, device, repeat=20):
    wait = torch.cuda.synchronize if device == "cuda" else lambda: None
    run()  # lần đầu có phần khởi động, bỏ đi
    wait()
    start = time.perf_counter()
    for _ in range(repeat):
        run()
    wait()  # đợi GPU làm hết việc trong hàng đợi
    return (time.perf_counter() - start) / repeat


device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(300, 300, device=device)
print(measure(lambda: x @ x, device) > 0)
```

Vài hệ quả khác của việc chạy không đồng bộ:

- `.item()`, `.cpu()`, `print(tensor)`, `if tensor > 0:` đều **bắt CPU đợi**, vì cần giá trị thật. Trong lúc đợi, CPU không xếp thêm được việc nào. GPU làm xong thì hàng đợi đã rỗng, nên tới lượt GPU ngồi chờ CPU. Chỉ cần mỗi bước có một dòng như vậy là đã chậm đi.
- Lỗi trên GPU, như chỉ số vượt quá bảng embedding, hiện ra ở một dòng **sau** dòng gây lỗi, vì lúc phép đó chạy thì Python đã đi tiếp. Muốn thấy đúng dòng thì chạy `CUDA_LAUNCH_BLOCKING=1 python train.py`. Phần đứng trước `python` là một *biến môi trường*, tức thiết lập đặt trước khi chương trình chạy. Thiết lập này bắt CPU đợi xong từng phép rồi mới đi tiếp. Cách khác là chạy lại trên CPU để có thông báo rõ hơn.

## 5. Bộ nhớ GPU: caching allocator

Muốn có bộ nhớ GPU thì phải xin qua *driver*, phần mềm của hãng GPU đứng giữa chương trình và card. Việc này rất chậm, mà mỗi bước huấn luyện tạo rồi bỏ hàng nghìn tensor. Vì vậy khi một tensor bị xóa, PyTorch **không trả** bộ nhớ cho driver mà giữ lại để dùng cho tensor sau. Phần của PyTorch lo việc này gọi là *caching allocator*. Vì có phần giữ lại đó, ba con số sau khác nhau:

| Con số | Nghĩa |
|---|---|
| `torch.cuda.memory_allocated()` | các tensor đang sống chiếm bao nhiêu |
| `torch.cuda.memory_reserved()` | PyTorch đang giữ bao nhiêu từ driver |
| `nvidia-smi` | phần giữ, cộng thêm phần của CUDA và các chương trình khác |

Vậy `del x` làm con số đầu giảm, còn `nvidia-smi` thì không đổi. Đó không phải rò rỉ.

**Phân mảnh.** Giữ sẵn 10 GB nhưng toàn mảnh 100 MB rời nhau thì vẫn không có chỗ cho một tensor 1 GB. Thông báo hết bộ nhớ có dòng *reserved but unallocated*: số này lớn là dấu hiệu phân mảnh. Đặt biến môi trường `PYTORCH_ALLOC_CONF=expandable_segments:True` thường giúp (các bản cũ dùng tên `PYTORCH_CUDA_ALLOC_CONF`).

**`torch.cuda.empty_cache()`** trả phần đang giữ mà không dùng cho driver. Nó không giải phóng tensor nào còn sống, nên hiếm khi cứu được lỗi hết bộ nhớ của chính chương trình đó, và làm các bước sau chậm đi. Nó có ích khi một chương trình **khác** cần dùng chung GPU.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Dispatcher là bảng tra (phép, khóa) ra hàm. Autocast, autograd, version counter, rồi tới tính thật: mỗi lớp làm phần mình và gọi lớp kế.
    2. Gọi một phép có chi phí cố định. Ít phép lớn tốt hơn nhiều phép nhỏ.
    3. GPU chạy không đồng bộ và bộ nhớ được giữ lại để dùng tiếp. Vì vậy đo thời gian phải `synchronize`, đo bộ nhớ phải nhìn `memory_allocated`.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"PyTorch chậm vì Python."** Chỉ đúng khi các phép quá nhỏ. Khi GPU bận 100% thì Python chạy trước và đang đợi.
    - **"`empty_cache()` sửa lỗi hết bộ nhớ."** Allocator đã tự làm việc đó trước khi báo lỗi.
    - **"Hết bộ nhớ ở bước đầu tiên và ở bước 500 cùng một nguyên nhân."** Ở bước đầu là mô hình hoặc batch quá lớn. Ở bước 500 thường là rò rỉ đồ thị, hoặc một batch dài bất thường.

## 7. Câu hỏi phỏng vấn

??? question "Kể chuyện gì xảy ra khi chạy `c = a + b`, với cả hai trên GPU và `a` cần gradient."
    Python gọi `Tensor.__add__`, hàm này chuyển vào C++ và gọi `aten::add` qua dispatcher. Dispatcher gộp khóa của hai input. Lớp autocast (nếu bật) xem có cần đổi kiểu số. Lớp autograd tạo `AddBackward0`, nối `next_functions` tới `AccumulateGrad` của `a`. Lớp kế lo version counter và view. Cuối cùng kernel CUDA xin bộ nhớ từ caching allocator, xếp phép cộng vào hàng đợi của GPU rồi trả về ngay. `c` được trả cho Python với `grad_fn` đã gắn, có thể trước khi GPU cộng xong.

??? question "Làm sao thêm một phép tính mới viết bằng C++ hay CUDA vào PyTorch?"
    Đăng ký tên và kiểu input với `TORCH_LIBRARY`, đăng ký kernel cho từng khóa (`CPU`, `CUDA`) với `TORCH_LIBRARY_IMPL`, và đăng ký backward ở khóa `Autograd` hoặc bọc bằng `autograd.Function`. Thêm bản cho khóa `Meta` (chỉ tính shape) thì `torch.compile` mới dùng được. Trong Python có `torch.library.custom_op` làm phần lớn việc này.

??? question "GPU chỉ bận 40%. Tìm nguyên nhân thế nào?"
    Thường là GPU đang đợi. Thử thay DataLoader bằng một batch giả cố định: nhanh hẳn lên thì nghẽn ở đọc dữ liệu, tăng `num_workers`, bật `pin_memory` (giải thích ở bài [D3](../d-so-sanh/03-toc-do-bo-nho.md) mục 7), chuyển phần xử lý nặng ra trước. Nếu vẫn chậm thì tìm `.item()` hay `print` trong vòng lặp, và các phép quá nhỏ. `torch.profiler` cho dòng thời gian của CPU và GPU cạnh nhau, khoảng trống trên dòng GPU chỉ ra chỗ phải đợi.

## 8. Bài tập

1. **(Cơ bản)** Dùng `Logger` ở mục 3 xem `x.softmax(-1).log()` và `x.log_softmax(-1)` gọi những phép nào.

??? success "Lời giải"
    Cách đầu gọi `_softmax` rồi `log`, cách sau gọi một phép `_log_softmax`. Bản gộp ổn định hơn về số học (bài A4, mục 3).

2. **(Trung bình)** Viết một `TorchDispatchMode` báo lỗi ngay khi có phép nào cho ra `nan`. So với `set_detect_anomaly`.

??? success "Lời giải"
    ```python
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode


    class NanGuard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.is_floating_point() and out.isnan().any():
                raise FloatingPointError(f"nan sinh ra từ {func}")
            return out


    try:
        with NanGuard():
            torch.log(torch.tensor([-1.0]))
    except FloatingPointError as error:
        print(error)  # nan sinh ra từ aten.log.default
    ```

    Cách này bắt được cả forward lẫn backward, ngay tại phép gây lỗi. `set_detect_anomaly` chỉ kiểm tra gradient ở backward, bù lại nó chỉ ra dòng forward tương ứng. Cả hai đều chậm, chỉ bật khi tìm lỗi.

3. **(Khó)** `torch.func.vmap(torch.dot)(a, b)` chạy được dù `torch.dot` chỉ nhận vector. Dùng ý tưởng dispatcher để giải thích.

??? success "Lời giải"
    `vmap` bọc input thành tensor đặc biệt mang khóa `FuncTorchBatched`, có ưu tiên cao. Khi gọi `dot`, dispatcher thấy khóa này và chạy **batching rule** của `dot`, tức cách làm `dot` cho cả batch, chẳng hạn bằng `bmm`. Hàm `torch.dot` nhìn thấy tensor một chiều, còn trục batch được giấu đi. JAX làm cùng ý tưởng bằng cơ chế khác, xem bài C4.
