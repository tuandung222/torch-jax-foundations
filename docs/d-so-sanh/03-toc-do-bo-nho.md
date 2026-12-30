# D3. Tốc độ và bộ nhớ

!!! abstract "Học xong bài này"
    - Nhẩm được một mô hình cần bao nhiêu bộ nhớ để huấn luyện, và phần nào lớn nhất.
    - Có danh sách cách giảm bộ nhớ, biết mỗi cách đánh đổi gì.
    - Xác định được chương trình đang nghẽn ở đâu trước khi tối ưu.

    **Cần biết trước:** bài [B4](../b-torch/04-hook-custom.md) mục 4, [B5](../b-torch/05-vong-huan-luyen.md) mục 3 và 6, [B6](../b-torch/06-duong-di-cua-mot-op.md) mục 4 và 5.

    **Cách đọc:** đọc hết. Mục 1 và 4 hay được hỏi dưới dạng "nhẩm trên bảng".

!!! predict "Dự đoán trước khi đọc"
    1. Mô hình 1 tỉ tham số, huấn luyện bằng Adam ở float32. Chưa tính activation thì cần mấy GB?
    2. Tăng batch size gấp đôi thì phần bộ nhớ nào tăng, phần nào không?

## 1. Bộ nhớ gồm bốn phần

| Phần | Cỡ | Tăng theo batch? |
|---|---|---|
| Tham số | số tham số × 4 byte (float32) | không |
| Gradient | như tham số | không |
| Trạng thái Adam | gấp đôi tham số | không |
| Activation giữ cho backward | theo batch × độ dài × dim × số lớp | **có** |

Với 1 tỉ tham số: $4+4+8=16$ GB, chưa có activation. Đó là đáp án câu dự đoán đầu. Đáp án câu thứ hai nằm ở cột cuối của bảng: tăng batch gấp đôi thì chỉ activation tăng gấp đôi, ba phần kia giữ nguyên.

Activation khó nhẩm hơn vì phụ thuộc vào phép nào giữ gì. Cứ đo thử trên một khối Transformer, bằng hook trên các giá trị được giữ:

```python
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        h = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(B, T, D))
        return x + self.down(torch.relu(self.up(self.n2(x))))


block, x = Block(64, 4), torch.randn(2, 128, 64, requires_grad=True)
weights, kept = {p.untyped_storage().data_ptr() for p in block.parameters()}, {}


def pack(t):
    where = t.untyped_storage().data_ptr()
    if where not in weights:
        kept[where] = t.untyped_storage().nbytes()  # mỗi vùng nhớ chỉ đếm một lần
    return t


with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    y = block(x)
print("activation giữ lại, tính theo số lần cỡ của x:", round(sum(kept.values()) / x.nbytes))
```

```text
activation giữ lại, tính theo số lần cỡ của x: 12
```

Vậy một khối giữ khoảng 12 lần cỡ của $x$, tức $12\times B\times T\times D$ số. Con số 12 gồm:

- input của LayerNorm thứ nhất, của lớp `qkv`, của lớp `out`, của LayerNorm thứ hai, của lớp `up`: 5 tensor cỡ $x$
- $q$, $k$, $v$: 3
- output của ReLU, rộng gấp 4: 4

Vài thống kê nhỏ của LayerNorm cộng lại chỉ khoảng 0.1.

Nhẩm cho mô hình 32 lớp, $D=4096$, $T=2048$, batch 1, ở 16 bit: mỗi tensor cỡ $x$ là $2048\times4096\times2\approx17$ MB. Nhân với 12 và với 32 lớp là khoảng 6.4 GB cho **mỗi** câu trong batch. Kiến trúc khác thì con số 12 cũng khác, nhưng cách nhẩm giữ nguyên.

## 2. Hết bộ nhớ: thử gì trước

Xếp từ ít mất mát tới nhiều:

| Cách | Giảm phần nào | Đổi lại |
|---|---|---|
| `no_grad` khi đánh giá, sửa rò rỉ đồ thị | activation | không mất gì |
| bfloat16 với `autocast` | activation còn khoảng một nửa | sai số lớn hơn một chút |
| `scaled_dot_product_attention` | ma trận $T\times T$ | không mất gì |
| giảm batch, thêm gradient accumulation | activation | chậm hơn một chút |
| activation checkpointing | activation | thêm khoảng một forward |
| optimizer 8-bit (lưu trạng thái Adam bằng 1 byte mỗi số), hoặc LoRA (đóng băng trọng số gốc, chỉ học vài ma trận nhỏ thêm vào) | trạng thái Adam; với LoRA thì cả gradient | có thể ảnh hưởng chất lượng |
| FSDP, chia qua nhiều GPU | tất cả | tốn thời gian trao đổi (bài [D4](04-nhieu-gpu.md)) |

Câu trả lời tốt bắt đầu bằng "**phần nào** đang chiếm nhiều nhất?". Mô hình nhỏ, batch lớn thì phần lớn nhất là activation, nên checkpointing giúp nhiều. Mô hình lớn, batch 1 thì phần lớn nhất là tham số và trạng thái Adam, nên checkpointing gần như vô ích.

Muốn biết dòng code nào cấp phát bộ nhớ, gọi `torch.cuda.memory._record_memory_history()` ở đầu chương trình, rồi `torch.cuda.memory._dump_snapshot("mem.pkl")` để lưu ra file. Kéo file đó vào trang pytorch.org/memory_viz thì có biểu đồ bộ nhớ theo thời gian. Trong JAX là `jax.profiler.save_device_memory_profile`.

## 3. Checkpoint bao nhiêu đoạn là vừa

Mạng $n$ lớp chia thành $k$ đoạn: giữ $k$ input của đoạn, và khi đi ngược thì tạm giữ $n/k$ activation của đoạn đang tính. Tổng $k+n/k$.

![Bộ nhớ activation theo số đoạn, mạng 100 lớp](../assets/d3-checkpoint.svg)

Với $n=100$: 2 đoạn cần $2+50=52$, 10 đoạn cần $10+10=20$, 50 đoạn cần $50+2=52$. Nhỏ nhất khi $k=\sqrt n$. Chia quá ít hay quá nhiều đều tốn.

Thực tế hay checkpoint **từng khối** Transformer, tức $k$ bằng số khối. Mỗi khối giữ một input thay vì hơn chục tensor, vừa đơn giản vừa đã giảm được nhiều.

## 4. Nhẩm thời gian

Nhân ma trận $m\times n$ với $n\times p$ cần khoảng $2mnp$ phép tính (một nhân, một cộng cho mỗi số hạng). Với ba cạnh $4096$: $2\times4096^3\approx1.4\times10^{11}$. Giả sử GPU đạt $5\times10^{13}$ phép mỗi giây ở 16 bit (khi nhẩm thật thì tra con số của GPU đang dùng). Phép nhân này mất cỡ 3 mili giây.

Với Transformer, forward tốn khoảng $2\times\text{số tham số}$ phép tính cho **mỗi token**, vì mỗi trọng số được nhân một lần và cộng một lần. Backward tốn khoảng gấp đôi forward (bài [A2](../a-dao-ham/02-forward-reverse.md)), nên cả hai là $2+4=6$ lần số tham số. Mô hình 1 tỉ tham số, batch 8 câu dài 1024: $6\times10^9\times8192\approx5\times10^{13}$, tức khoảng một giây trên GPU nói trên.

Đo được chậm hơn con số nhẩm 2 tới 3 lần thì bình thường. Chậm hơn 20 lần thì có chỗ nghẽn đáng đi tìm.

## 5. Nghẽn ở đâu

| Dấu hiệu | Nghẽn ở | Xử lý |
|---|---|---|
| thay dữ liệu bằng batch giả cố định thì nhanh hẳn | đọc dữ liệu | thêm worker, `pin_memory`, xử lý trước |
| GPU rảnh nhiều, một nhân CPU chạy 100% | Python và dispatcher | `torch.compile`, gộp phép nhỏ, bỏ `.item()` |
| GPU bận, nhưng số phép tính mỗi giây thấp xa mức tối đa của GPU | đọc ghi bộ nhớ GPU | gộp các phép từng phần tử bằng `torch.compile` hoặc `jit`, bớt những chỗ chép tensor |
| GPU bận, gần tốc độ tối đa | chính phép tính | kiểu số nhỏ hơn, mô hình nhỏ hơn, thêm GPU |

Luôn đo trước khi sửa. Đo đúng cách: bỏ vài lần chạy đầu, `torch.cuda.synchronize()` hoặc `block_until_ready()` trước khi bấm giờ, lặp nhiều lần rồi lấy trung vị.

```python
import torch
from torch.profiler import ProfilerActivity, profile

model, x = torch.nn.Linear(512, 512), torch.randn(64, 512)
with profile(activities=[ProfilerActivity.CPU]) as prof:
    model(x).relu().sum().backward()
names = {event.key for event in prof.key_averages()}
print("thấy cả forward và backward:", {"aten::linear", "AddmmBackward0"} <= names)
```

```text
thấy cả forward và backward: True
```

Đoạn code chỉ kiểm tra rằng profiler ghi được cả hai chiều: `aten::linear` là lớp tuyến tính ở forward, `AddmmBackward0` là nút backward của nó. Khi dùng thật thì in `prof.key_averages().table(sort_by="self_cpu_time_total")`, được bảng các phép tốn thời gian nhất. Hoặc gọi `prof.export_chrome_trace("trace.json")` rồi mở file bằng Perfetto (ui.perfetto.dev), trang web vẽ các phép theo dòng thời gian. JAX dùng `jax.profiler.trace(thư_mục)`.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Tham số, gradient, trạng thái Adam: 16 byte mỗi tham số, không phụ thuộc batch. Activation thì tăng theo batch.
    2. Hết bộ nhớ thì hỏi phần nào lớn nhất trước, rồi mới chọn cách.
    3. Đo rồi mới tối ưu: dữ liệu, Python, bộ nhớ GPU, hay phép tính.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"`nvidia-smi` báo GPU 100% nghĩa là đã tận dụng hết."** Con số đó chỉ cho biết phần thời gian có **ít nhất một** kernel đang chạy, không cho biết kernel đó dùng bao nhiêu năng lực.
    - **"Batch lớn hơn luôn nhanh hơn."** Tới khi GPU đã bận hết thì thời gian mỗi mẫu không giảm nữa.
    - **"Bộ nhớ lúc suy luận bằng lúc huấn luyện chia bốn."** Con số bốn lấy từ 16 byte mỗi tham số lúc huấn luyện so với 4 byte lúc suy luận, nên chỉ đúng cho phần tham số. Activation cũng giảm gần hết, vì không phải giữ cho backward. Ngược lại, mô hình ngôn ngữ cần thêm chỗ cho KV cache (bài [D1](01-cung-mot-mang.md) mục 7).

## 7. Câu hỏi phỏng vấn

??? question "Vì sao bước đầu tiên chạy được mà bước thứ hai mới hết bộ nhớ?"
    Adam chỉ tạo trạng thái ở lần `step()` đầu tiên. Lúc đó backward đã xong, activation đã được trả lại, nên vẫn đủ chỗ. Sang bước hai, forward phải giữ activation trong khi bộ nhớ đã có thêm hai mảng, mỗi mảng cỡ bằng tham số. Ngoài ra, nếu còn giữ `loss` hay output của bước trước, đồ thị cũ vẫn sống khi forward mới bắt đầu.

??? question "Tăng `num_workers` của DataLoader mà không nhanh hơn. Giải thích."
    Có thể dữ liệu không phải chỗ nghẽn. Nếu đúng là chỗ nghẽn thì: ổ đĩa đã hết băng thông, số nhân CPU không đủ, hoặc thời gian nằm ở việc chuyển dữ liệu giữa các tiến trình và lên GPU. Thử `pin_memory=True` với `non_blocking=True`, và chuyển phần xử lý nặng ra làm trước.

??? question "`pin_memory` làm gì?"
    Bộ nhớ thường của CPU có thể bị hệ điều hành chuyển chỗ, nên GPU không đọc thẳng được mà phải chép qua một vùng trung gian. Vùng *pinned* bị ghim cố định, GPU đọc thẳng, và việc chép chạy được song song với phép tính khi dùng `non_blocking=True`.

## 8. Bài tập

1. **(Cơ bản)** GPU 24 GB. Mô hình 1 tỉ tham số, Adam, float32. Còn bao nhiêu cho activation? Đổi sang LoRA với 1% tham số được học, trọng số gốc ở 16 bit thì sao?

??? success "Lời giải"
    Còn $24-16=8$ GB. Với LoRA: trọng số gốc 2 GB, phần học 10 triệu tham số × 16 byte = 0.16 GB, còn khoảng 21.8 GB.

2. **(Trung bình)** Với code ở mục 1, thay `scaled_dot_product_attention` bằng bản tự viết (softmax rồi nhân). Activation tăng bao nhiêu? Tăng $T$ gấp đôi thì sao?

??? success "Lời giải"
    Có thêm ma trận trọng số cỡ $B\times h\times T\times T$, có thể cả bản trước softmax. So với $x$ là $hT/D$ lần, ở đây $4\times128/64=8$ lần cho mỗi bản. $T$ gấp đôi thì phần này gấp **bốn**, các phần khác gấp đôi.

3. **(Khó)** Mỗi lớp giữ $a$ đơn vị activation bên trong, còn input của một lớp chỉ là 1 đơn vị. Checkpoint từng lớp với mạng $n$ lớp thì bộ nhớ cao nhất là bao nhiêu? So với không checkpoint.

??? success "Lời giải"
    Không checkpoint: $na$. Checkpoint từng lớp: $n$ input và activation bên trong của một lớp đang tính: $n+a$. Với $n=32$, $a=12$: từ 384 xuống 44. Vì vậy trong thực tế ít khi cần chia theo $\sqrt n$.
