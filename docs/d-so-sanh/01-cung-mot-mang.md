# D1. Attention ở hai thư viện

!!! abstract "Học xong bài này"
    - Viết được causal self-attention bằng cả hai thư viện, và kiểm tra bằng hàm có sẵn.
    - Dịch qua lại giữa hai cách viết mà không phải tra cứu.
    - Trả lời được câu "khi nào chọn JAX, khi nào chọn PyTorch" bằng lý do cụ thể.

    **Cần biết trước:** bài [B1](../b-torch/01-tensor.md) mục 4, [B5](../b-torch/05-vong-huan-luyen.md), [C7](../c-jax/07-huan-luyen.md).

    **Cách đọc:** tự viết bản PyTorch trước khi xem mục 2. Đây là đề code trực tiếp hay gặp nhất.

!!! predict "Dự đoán trước khi đọc"
    1. Trong causal attention, điền $-\infty$ vào mask trước hay sau softmax? Điền 0 vào sau softmax thì sai ở đâu?
    2. Bản JAX có cần trục batch trong code không?

## 1. Đề bài

Đầu vào $x$ cỡ `(batch, T, dim)`. Mỗi token nhìn chính nó và các token **trước** nó. Với $h$ head, mỗi head có $d=\text{dim}/h$ chiều:

$$
\text{out}=\operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt d}+M\Big)V,\qquad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}
$$

$M$ là causal mask. Hàng $i$ là token đang nhìn, cột $j$ là token được nhìn. Ô có $j>i$ là token tương lai, nên bị cộng $-\infty$.

Trước khi viết, nói shape của từng bước. Đây là điều người chấm muốn nghe:

| Bước | Shape |
|---|---|
| `q, k, v` sau lớp tuyến tính | `(B, T, dim)` |
| tách head, đưa trục head lên trước | `(B, h, T, d)` |
| `q @ k.transpose(-2, -1)` | `(B, h, T, T)` |
| nhân với `v` | `(B, h, T, d)` |
| đưa trục head về, ghép lại | `(B, T, dim)` |

**Câu dự đoán đầu:** phải điền $-\infty$ **trước** softmax, để token tương lai nhận trọng số đúng bằng 0. Nếu softmax trước rồi mới đặt 0 thì sai ở hai chỗ. Thứ nhất, tổng mỗi hàng không còn bằng 1. Thứ hai, và tệ hơn: softmax chia mỗi số cho tổng của cả hàng, mà tổng đó đã gồm cả token tương lai. Đổi token tương lai thì các trọng số còn lại vẫn đổi theo.

## 2. PyTorch

```python
import math

import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim, heads, max_len=64):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        future = torch.ones(max_len, max_len, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        B, T, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(self.future[:T, :T], -torch.inf).softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, dim))


torch.manual_seed(0)
layer, x = Attention(dim=8, heads=2), torch.randn(3, 5, 8)
y = layer(x)
changed = x.clone()
changed[:, 3:] = 0  # sửa token 3 và 4
print(y.shape, "| token 0..2 không đổi:", torch.allclose(y[:, :3], layer(changed)[:, :3]))
```

```text
torch.Size([3, 5, 8]) | token 0..2 không đổi: True
```

Dòng kiểm tra cuối là thói quen nên có: sửa tương lai, xem quá khứ có đổi không. Nó bắt được mọi trường hợp nhìn thấy tương lai, nhưng không bắt được mask che quá tay (che luôn token hiện tại hoặc quá khứ), nên vẫn cần so với hàm có sẵn. Khi phỏng vấn, viết xong rồi tự kiểm tra như vậy cũng cho thấy cách làm việc cẩn thận.

Trong code thật, phần tính `scores`, `weights` và nhân với `v` được thay bằng một hàm có sẵn: `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, với `F` là `torch.nn.functional`. Trên GPU, hàm này có thể dùng FlashAttention, cách tính attention theo từng khối nhỏ để không phải lưu cả ma trận $T\times T$.

## 3. JAX

Viết cho **một** câu, không có trục batch, rồi `vmap`. Đó là đáp án câu dự đoán thứ hai.

Để kiểm tra, tạo trọng số bằng numpy rồi đưa cùng bộ số đó vào hai bên: hàm `attention` viết bằng JAX, và `scaled_dot_product_attention` có sẵn của PyTorch. Hai bên trùng nhau thì bản JAX đúng.

Ở phía PyTorch, mỗi token có 24 số, xếp lần lượt $q$ (8), $k$ (8), $v$ (8). `.view(3, 5, 6, 4)` cắt thành 6 nhóm 4 số: hai nhóm đầu là hai head của $q$, hai nhóm giữa của $k$, hai nhóm cuối của $v$.

```python
import math

import jax
import jax.numpy as jnp
import numpy as np
import torch


def attention(params, x, heads):  # x: (T, dim)
    T, dim = x.shape
    q, k, v = jnp.split(x @ params["qkv"], 3, axis=-1)
    q, k, v = (t.reshape(T, heads, -1).transpose(1, 0, 2) for t in (q, k, v))
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(dim // heads)
    future = jnp.triu(jnp.ones((T, T), dtype=bool), 1)
    weights = jax.nn.softmax(jnp.where(future, -jnp.inf, scores), axis=-1)
    return (weights @ v).transpose(1, 0, 2).reshape(T, dim) @ params["out"]


rng = np.random.default_rng(0)
x = rng.normal(size=(3, 5, 8)).astype(np.float32)
params = {
    "qkv": rng.normal(size=(8, 24)).astype(np.float32),
    "out": rng.normal(size=(8, 8)).astype(np.float32),
}
ours = jax.vmap(attention, in_axes=(None, 0, None))(params, x, 2)

q, k, v = (
    torch.tensor(x @ params["qkv"]).view(3, 5, 6, 4)[:, :, i * 2 : i * 2 + 2].transpose(1, 2)
    for i in range(3)
)
heads = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
theirs = heads.transpose(1, 2).reshape(3, 5, 8).numpy() @ params["out"]
print("trùng với scaled_dot_product_attention:", np.allclose(ours, theirs, atol=1e-5))
```

```text
trùng với scaled_dot_product_attention: True
```

Một bẫy khi chép trọng số: `nn.Linear` lưu ma trận dạng `(out, in)` và tính $xW^\top$, còn code JAX ở trên dùng `(in, out)` và tính $xW$. Chuyển qua lại phải chuyển vị.

## 4. Bảng dịch từ PyTorch sang JAX

| Việc | PyTorch | JAX |
|---|---|---|
| gán vào mảng | `x[i] = v` | `x = x.at[i].set(v)` |
| ngắt gradient | `x.detach()` | `jax.lax.stop_gradient(x)` |
| gradient theo tham số | `loss.backward(); p.grad` | `jax.grad(loss_fn)(params)` |
| backward tự viết | `autograd.Function` | `jax.custom_vjp` |
| số ngẫu nhiên | `torch.randn(3)` | `jax.random.normal(key, (3,))` |
| biên dịch | `torch.compile(f)` | `jax.jit(f)` |
| chạy cho batch | thường viết sẵn trục batch, hoặc `torch.func.vmap` | `jax.vmap(f)` |
| đợi thiết bị xong | `torch.cuda.synchronize()` | `y.block_until_ready()` |
| bỏ activation, tính lại | `torch.utils.checkpoint.checkpoint` | `jax.checkpoint` |
| đổi thứ tự trục | `x.permute(1, 0, 2)` | `x.transpose(1, 0, 2)` |
| đổi hai trục | `x.transpose(1, 2)` | `x.swapaxes(1, 2)` |
| in giá trị trong hàm đã biên dịch | `print(x)`, nhưng gây graph break | `jax.debug.print("{x}", x=x)` |

Hai dòng về đổi trục là chỗ dễ viết nhầm nhất: cùng tên `transpose` nhưng nhận tham số khác nhau.

## 5. Khi nào chọn PyTorch, khi nào chọn JAX

**PyTorch hợp hơn khi:** dùng lại mô hình và công cụ có sẵn, cần dò lỗi từng dòng, `if` và vòng lặp thay đổi theo dữ liệu, hoặc cả nhóm đã quen.

**JAX hợp hơn khi:** chạy trên TPU, cần ghép nhiều phép biến đổi (gradient từng mẫu, đạo hàm bậc cao, nhiều mô hình song song), hoặc bài toán mô phỏng khoa học. Viết code như cho một thiết bị rồi chia ra nhiều thiết bị bằng sharding cũng là điểm mạnh.

Câu trả lời tốt nói được **cái giá** của mỗi lựa chọn. PyTorch: phải cẩn thận với trạng thái và in-place, `torch.compile` có thể bị ngắt đồ thị. JAX: phải viết hàm thuần với shape cố định, thời gian biên dịch đáng kể, thông báo lỗi khó đọc hơn, ít mô hình có sẵn hơn.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Attention: nói shape trước, điền $-\infty$ trước softmax, kiểm tra bằng cách sửa tương lai.
    2. JAX viết cho một mẫu rồi `vmap`. PyTorch viết sẵn trục batch.
    3. Khi so sánh hai thư viện, nói về cái giá phải trả, không chỉ về ưu điểm.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"JAX nhanh hơn PyTorch."** Phụ thuộc mô hình, thiết bị và cách viết. Khi phần lớn thời gian nằm trong phép nhân ma trận lớn, cả hai gọi những kernel tương đương.
    - **"PyTorch thì động, JAX thì tĩnh."** Đúng với mặc định, nhưng `torch.compile` và JAX không có `jit` làm ranh giới này mờ đi.
    - **"Cùng seed thì hai thư viện cho cùng số."** Không. Hai bộ sinh số khác nhau. Muốn so thì tạo bằng numpy rồi đưa vào cả hai.

## 7. Câu hỏi phỏng vấn

??? question "Vì sao chia cho $\sqrt d$?"
    Giả sử các thành phần của $q$ và $k$ độc lập, trung bình 0, phương sai 1. Khi đó $q\cdot k$ là tổng của $d$ tích, mỗi tích có phương sai 1, nên có phương sai $d$. Với $d$ lớn, các điểm số chênh nhau nhiều, và softmax dồn gần hết trọng số vào một token. Lúc đó nhích điểm số một chút thì trọng số hầu như không đổi, tức gradient gần bằng 0. Chia cho $\sqrt d$ đưa phương sai về 1.

??? question "Độ phức tạp của attention? KV cache làm gì?"
    Thời gian $O(T^2\cdot\text{dim})$, bộ nhớ cho ma trận trọng số $O(hT^2)$. Khi sinh từng token, $K$ và $V$ của các token cũ không đổi. KV cache là chỗ giữ lại hai thứ đó. Mỗi bước chỉ cần tính $Q$, $K$, $V$ của token mới, rồi cho token mới nhìn các token trước. Tính theo $T$, mỗi bước giảm từ $O(T^2)$ còn $O(T)$. Đổi lại phải tốn bộ nhớ cho cache, cỡ $2\times\text{lớp}\times T\times\text{dim}$.

??? question "Chuyển mô hình từ PyTorch sang JAX. Kiểm tra thế nào cho chắc?"
    Tạo input bằng numpy, chuyển trọng số (nhớ chuyển vị các lớp tuyến tính), so output **từng lớp** từ dưới lên, ở float64 hoặc float32 với sai số cho phép. Sau đó so gradient, rồi mới so một bước optimizer. Các khác biệt mặc định hay gặp: epsilon của LayerNorm, bản xấp xỉ của GELU, thứ tự trục của tích chập.

## 8. Bài tập

1. **(Cơ bản)** Thêm padding mask cho bản PyTorch: `lengths` cho số token thật của mỗi câu. Shape của mask là gì?

??? success "Lời giải"
    `pad = torch.arange(T)[None] >= lengths[:, None]`, shape `(B, T)`. Cần che **cột** (token được nhìn tới), nên thêm hai trục: `pad[:, None, None, :]`, shape `(B, 1, 1, T)`. Gộp với causal mask bằng `|`.

2. **(Trung bình)** Viết KV cache cho bản PyTorch rồi kiểm tra: sinh từng token một cho cùng kết quả với chạy cả câu.

??? success "Lời giải"
    Nhận thêm `past = (k, v)`, ghép dọc trục `T`: `k = torch.cat([past_k, k], dim=2)`. Khi chỉ đưa vào một token mới thì không cần mask, vì mọi token trong cache đều ở quá khứ. Kata `kata_10_kv_cache` ở bài [E2](../e-phong-van/02-bai-code.md) có test.

3. **(Khó)** Bản JAX tạo `future` bên trong hàm. Trong `jit`, nó có bị tính lại mỗi lần gọi không?

??? success "Lời giải"
    `T` là static nên mask không phụ thuộc giá trị input nào. XLA có thể tính trước nó lúc biên dịch và coi như hằng số (*constant folding*), hoặc sinh code tính lại nếu mảng quá lớn. Cả hai trường hợp đều rẻ so với phép nhân ma trận.
