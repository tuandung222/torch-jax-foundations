# B4. Hook, phép tự viết, checkpointing

!!! abstract "Học xong bài này"
    - Dùng hook để xem và sửa gradient mà không đụng vào code mô hình.
    - Viết được `torch.autograd.Function` có backward riêng, và biết khi nào cần.
    - Tự viết gradient checkpointing, tính được nó tiết kiệm bao nhiêu.

    **Cần biết trước:** bài [B2](02-do-thi-autograd.md).

    **Cách đọc:** đọc hết. Mục 4 hay được hỏi ở vị trí huấn luyện mô hình lớn.

!!! predict "Dự đoán trước khi đọc"
    1. `torch.round(x)` có gradient bằng bao nhiêu? Vậy huấn luyện mô hình lượng tử hóa (*quantization*) kiểu gì?
    2. Mạng 100 lớp. Nếu chỉ giữ activation của 10 lớp thì backward phải chạy thêm khoảng bao nhiêu forward?

## 1. Hook: chen vào giữa đường đi

**Hook** là một hàm ta đưa cho PyTorch và nhờ nó gọi khi một sự kiện xảy ra. Có hai loại hay dùng.

*Hook trên tensor* chạy khi gradient của tensor đó vừa tính xong. Trả về một giá trị thì giá trị đó thay thế gradient:

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
h = x * 3
h.register_hook(lambda g: print("gradient tới h:", g))
h.register_hook(lambda g: g.clamp(max=0.5))  # sửa rồi mới cho đi tiếp
(h * torch.tensor([0.1, 5.0])).sum().backward()
print("gradient tới x:", x.grad)
```

```text
gradient tới h: tensor([0.1000, 5.0000])
gradient tới x: tensor([0.3000, 1.5000])
```

Hook thứ nhất chỉ in, không trả về gì, nên gradient giữ nguyên. Hook thứ hai chặn mọi số lớn hơn $0.5$, nên $(0.1,\,5.0)$ thành $(0.1,\,0.5)$. Đi ngược tiếp qua phép `x * 3` thì nhân với 3, ra $(0.3,\,1.5)$.

*Hook trên module* chạy ngay trước hoặc ngay sau forward (hay backward) của một lớp. Cách dùng phổ biến nhất là lấy activation ở giữa mạng mà không sửa mô hình. Hàm đưa vào `register_forward_hook` nhận ba thứ: chính lớp đó, input của forward, và output:

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
saved = {}
handle = model[1].register_forward_hook(lambda module, args, out: saved.update(relu=out.detach()))
model(torch.zeros(3, 4))
handle.remove()  # quên gỡ thì hook chạy mãi
print(saved["relu"].shape)
```

```text
torch.Size([3, 8])
```

Nhiều công cụ được xây bằng hook: công cụ ghi lại độ lớn (*norm*) của gradient ở từng lớp, Grad-CAM (tô màu vùng ảnh ảnh hưởng nhiều tới dự đoán), và cả DDP. DDP gắn hook vào `AccumulateGrad` để biết gradient nào đã tính xong, rồi gửi sang các GPU khác theo từng nhóm.

Hook chỉ chạy khi gọi `model(x)`, không chạy khi gọi thẳng `model.forward(x)`. Đó là lý do luôn nên gọi kiểu thứ nhất.

## 2. Tự viết backward

`torch.autograd.Function` cho phép tự định nghĩa cả hai chiều. Cần tới nó khi:

- phép tính không có đạo hàm có ích (làm tròn, lấy dấu),
- công thức gọn hơn hoặc ổn định hơn công thức autograd tự ghép,
- phép tính chạy ngoài PyTorch.

**Ví dụ: làm tròn.** Mô hình lượng tử hóa làm tròn trọng số về một số ít mức, để mỗi số tốn ít bit hơn. Vẽ hàm `round` ra thì được các bậc thang. Mỗi bậc là một đoạn nằm ngang, nên đạo hàm bằng **0** ở hầu hết mọi điểm. Đó là đáp án câu dự đoán đầu. Gradient bằng 0 thì tham số không đổi, mô hình không học được gì.

Mẹo thường dùng là **straight-through estimator**: forward vẫn làm tròn, backward coi như không làm tròn và cho gradient đi thẳng qua.

Vài chi tiết của cú pháp bên dưới:

- `ctx` (*context*) là hộp chứa PyTorch tạo riêng cho mỗi lần gọi, để chuyển đồ từ `forward` sang `backward`.
- `@staticmethod` nghĩa là hàm không nhận `self`.
- Phải gọi `RoundSTE.apply(x)` chứ không gọi `RoundSTE.forward(x)`, vì `apply` mới gắn nút vào đồ thị.

```python
import torch


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, grad):  # nhận gradient của output, trả gradient cho từng input
        return grad


x = torch.tensor([0.4, 1.6], requires_grad=True)
torch.round(x).sum().backward()
print("round thường:", x.grad)
x.grad = None
RoundSTE.apply(x).sum().backward()
print("round STE:   ", x.grad)
print("cách viết một dòng:", (x + (x.round() - x).detach()))
```

```text
round thường: tensor([0., 0.])
round STE:    tensor([1., 1.])
cách viết một dòng: tensor([0., 2.], grad_fn=<AddBackward0>)
```

Dòng cuối làm cùng việc đó bằng `detach`: giá trị là $x+(\text{round}(x)-x)=\text{round}(x)$, còn gradient chỉ đi qua số hạng $x$ đầu tiên. Mẹo này đáng nhớ, và cũng dùng được trong JAX với `stop_gradient`.

Gradient STE là gradient **sai có chủ ý**: nó chạy được trong thực tế, không phải vì đúng về toán. Mô hình lượng tử hóa huấn luyện được nhờ đúng mẹo này: forward dùng số đã làm tròn, backward coi như không làm tròn.

## 3. Giữ gì trong `ctx`

Khi backward cần một tensor của forward, đưa tensor đó vào `ctx.save_for_backward`, đừng gán `ctx.x = x`. Chỉ những thứ không phải tensor, như một con số hay một hàm, mới gán thẳng vào `ctx`.

Ví dụ là hàm softplus $\ln(1+e^x)$, có đạo hàm đúng bằng sigmoid của $x$. Với $x=500$ thì $e^{500}$ tràn số, nên forward dùng một dạng tương đương không bị tràn:

$$
\ln(1+e^x)=\max(x,0)+\ln(1+e^{-|x|}) .
$$

Trong code, `log1p(z)` là $\ln(1+z)$. Hàm `gradcheck` ở cuối so backward vừa viết với sai phân (bài [A4](../a-dao-ham/04-vjp-hay-gap.md) mục 4):

```python
import torch


class Softplus(torch.autograd.Function):
    """log(1 + e^x), không tràn số khi x lớn."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0) + torch.log1p(torch.exp(-x.abs()))

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * torch.sigmoid(x)


x = torch.tensor([-1.0, 0.5, 500.0], requires_grad=True)
Softplus.apply(x).sum().backward()
print(x.grad)
point = torch.randn(5, dtype=torch.float64, requires_grad=True)
print("gradcheck:", torch.autograd.gradcheck(Softplus.apply, (point,)))
```

```text
tensor([0.2689, 0.6225, 1.0000])
gradcheck: True
```

`save_for_backward` tham gia vào mọi cơ chế đã học: kiểm tra version, giải phóng sau backward, không tạo vòng tham chiếu (hai object trỏ vào nhau nên Python không dọn được ngay). Gán thẳng vào `ctx` thì mất hết, và dễ rò rỉ bộ nhớ khi giữ **output**.

Viết xong thì luôn chạy `gradcheck` với float64.

## 4. Gradient checkpointing

Bài A2 nói khi batch lớn, phần lớn bộ nhớ huấn luyện nằm ở activation phải giữ. Ý tưởng: **đừng giữ, cần thì tính lại**.

Mạng 100 lớp. Bình thường giữ activation của cả 100 lớp. Bây giờ chia thành 10 đoạn, mỗi đoạn 10 lớp:

- Forward: chỉ giữ input của mỗi đoạn, 10 cái.
- Backward: tới đoạn nào thì chạy lại forward của đoạn đó từ input đã giữ, có ghi đồ thị, rồi đi ngược qua nó. Lúc này giữ thêm activation của 10 lớp trong đoạn.

Lúc cao nhất chỉ giữ khoảng $10+10=20$ thay vì 100. Mỗi lớp chạy forward thêm một lần, nên tổng cộng tốn thêm **khoảng một forward**. Đó là đáp án câu dự đoán thứ hai: thêm một, không phải thêm mười.

Nếu forward tốn 1 và backward tốn 2 thì tổng đi từ 3 lên 4, tức chậm hơn khoảng 33%. Với $n$ lớp, chia thành $\sqrt n$ đoạn cho bộ nhớ cỡ $2\sqrt n$.

Tự viết được trong hơn mười dòng, nhờ `Function`:

- `forward` nhận hàm cần chạy (`run`) và input `x`. Nó chạy `run` trong `no_grad`, nên không giữ gì ngoài `x`.
- `backward` nhận `grad`, là gradient mà phần sau của mạng gửi về. Nó chạy lại `run`, lần này có ghi đồ thị, rồi gọi `out.backward(grad)` để đi ngược qua đồ thị nhỏ đó, bắt đầu từ `grad`.
- `backward` trả về hai giá trị vì `forward` có hai input: `None` cho `run`, vì `run` không phải tensor, và gradient cho `x`.

```python
import torch


class Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run, x):
        ctx.run = run
        ctx.save_for_backward(x)
        with torch.no_grad():  # không ghi đồ thị, nên không giữ activation
            return run(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        x = x.detach().requires_grad_()
        with torch.enable_grad():  # chạy lại, lần này có ghi
            out = ctx.run(x)
        out.backward(grad)  # gradient của tham số cộng thẳng vào .grad
        return None, x.grad


block = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
x = torch.randn(2, 4, requires_grad=True)
(plain,) = torch.autograd.grad(block(x).sum(), x)
Checkpoint.apply(block, x).sum().backward()
print("gradient bằng nhau:", torch.allclose(plain, x.grad))
```

```text
gradient bằng nhau: True
```

Bây giờ đếm xem checkpointing tiết kiệm được bao nhiêu trên mạng 100 lớp. `saved_tensors_hooks(pack, unpack)` cho ta chen vào lúc autograd giữ giá trị: `pack` chạy mỗi khi một tensor được giữ lại, `unpack` chạy khi backward lấy tensor đó ra. Ở đây `pack` ghi lại địa chỉ của tensor để đếm rồi trả nguyên tensor, còn `unpack` không làm gì (`lambda t: t`). Lớp `Checkpoint` ở trên có sẵn trong `src/mini/checkpoint.py`.

```python
import torch
from torch import nn

from mini.checkpoint import Checkpoint

torch.manual_seed(0)
layers = []
for _ in range(100):
    linear = nn.Linear(64, 64)
    nn.init.kaiming_normal_(linear.weight)  # để gradient không biến mất qua 100 lớp
    layers.append(nn.Sequential(linear, nn.ReLU()))
blocks = [nn.Sequential(*layers[i : i + 10]) for i in range(0, 100, 10)]
weights = {p.data_ptr() for block in blocks for p in block.parameters()}
x = torch.randn(32, 64, requires_grad=True)


def run(checkpoint):
    kept = set()  # địa chỉ các tensor được giữ lại, không kể trọng số

    def pack(t):
        if t.data_ptr() not in weights:
            kept.add(t.data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = x
        for block in blocks:
            h = Checkpoint.apply(block, h) if checkpoint else block(h)
        loss = h.square().sum()
    x.grad = None
    loss.backward()
    return len(kept), x.grad


plain, ckpt = run(False), run(True)
print("số activation giữ lại sau forward:", plain[0], "so với", ckpt[0])
print("gradient bằng nhau:", torch.allclose(plain[1], ckpt[1]))
```

```text
số activation giữ lại sau forward: 101 so với 11
gradient bằng nhau: True
```

101 gồm input `x` và 100 output của ReLU. 11 gồm input của 10 đoạn, cộng với output cuối mà `square()` trong loss giữ lại. Khi backward chạy tới một đoạn, đoạn đó tạm giữ thêm activation của 10 lớp bên trong, như đã tính ở trên.

Bản này cần input `x` có `requires_grad=True`. Lý do là `apply` chỉ nhìn các tensor được truyền thẳng vào nó, còn tham số của khối nằm bên trong `run` nên `apply` không thấy. Nếu `x` không cần gradient thì `apply` coi như cả phép này không cần gradient. Khi đó output không nối vào đồ thị, và tham số trong khối không nhận gradient.

Trong thực tế thì dùng `torch.utils.checkpoint.checkpoint(f, x, use_reentrant=False)`. Hàm này không cần điều kiện trên, và lo thêm hai việc mà bản tự viết bỏ qua:

- **Trạng thái ngẫu nhiên:** khôi phục lại trước khi chạy lần hai, để Dropout cho đúng mask cũ.
- **Kiểu số:** chạy lại với đúng thiết lập `autocast` của lần đầu (`autocast` chọn 16 hay 32 bit cho từng phép, bài [B5](05-vong-huan-luyen.md) mục 6).

*Reentrant* là kiểu cài đặt gọi một `backward()` lồng bên trong một `backward()` khác, như bản tự viết ở trên. Đặt `use_reentrant=False` thì PyTorch không làm vậy mà dùng `saved_tensors_hooks`.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Hook cho phép xem hoặc sửa activation và gradient mà không đổi code mô hình.
    2. `Function` để tự viết backward. Dùng `save_for_backward`, và kiểm tra bằng `gradcheck`.
    3. Checkpointing giữ ít activation và tính lại khi cần: bộ nhớ từ $n$ xuống cỡ $\sqrt n$, tốn thêm khoảng một forward.

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Checkpointing là lưu mô hình ra đĩa."** Trùng tên. *Model checkpoint* là lưu trọng số. *Activation checkpointing* là bỏ activation rồi tính lại.
    - **"Checkpointing làm gradient kém chính xác."** Gradient giống hệt, miễn là lần chạy lại cho cùng kết quả. Lớp có tính ngẫu nhiên hoặc có trạng thái là chỗ cần cẩn thận.
    - **"Cứ phép lạ là phải viết `Function`."** Nếu forward ghép từ các phép có sẵn thì autograd lo được. Chỉ viết khi cần gradient khác, ổn định hơn, hoặc rẻ hơn.

## 6. Câu hỏi phỏng vấn

??? question "Backward của `Function` phải trả về gì? Input không cần gradient thì sao?"
    Trả về đúng một giá trị cho **mỗi** input của `forward` (không kể `ctx`), theo thứ tự. Input không phải tensor hoặc không cần gradient thì trả `None`. Muốn khỏi tính thừa thì xem `ctx.needs_input_grad[i]`.

??? question "Checkpoint những lớp nào thì lợi nhất?"
    Lớp mà activation lớn nhưng tính lại rẻ. Phép nhân ma trận lớn thì tính lại đắt, còn phép kích hoạt, chuẩn hóa thì rẻ. *Selective checkpointing* giữ output của các phép đắt và tính lại phần còn lại. `torch.compile` làm việc này tự động khi chia đồ thị forward và backward: nó giải một bài toán *min-cut* trên đồ thị để chọn giữ gì (bài [B7](07-torch-compile.md) mục 5).

??? question "Muốn clip gradient theo chuẩn của cả mô hình, dùng hook trên từng tham số được không?"
    Không tiện. Hook chạy khi gradient của **một** tensor vừa xong, còn chuẩn toàn cục cần gradient của **mọi** tham số. Vì vậy `clip_grad_norm_` được gọi sau `backward()`, trước `step()`. Hook chỉ hợp với clip theo giá trị, hoặc theo chuẩn của từng tensor.

## 7. Bài tập

1. **(Cơ bản)** Dùng hook in chuẩn gradient theo **activation** của mỗi lớp trong mạng `Sequential` 5 lớp Linear và Sigmoid. Gradient thay đổi thế nào khi đi về đầu mạng?

??? success "Lời giải"
    Gắn `h.register_hook` cho mỗi activation. Với sigmoid, đạo hàm lớn nhất là $0.25$, nên gradient thường nhỏ dần khi đi về đầu mạng (*vanishing gradient*). Mức giảm còn phụ thuộc trọng số.

2. **(Trung bình)** Viết `GradReverse`: forward giữ nguyên, backward đổi dấu gradient và nhân với $\lambda$. Dùng trong domain adaptation.

??? success "Lời giải"
    ```python
    import torch


    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.scale = scale  # số thường thì gán vào ctx được
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.scale * grad, None


    x = torch.ones(2, requires_grad=True)
    GradReverse.apply(x, 0.5).sum().backward()
    print(x.grad)  # tensor([-0.5000, -0.5000])
    ```

3. **(Khó)** Đặt `nn.Dropout(0.5)` vào **bên trong** mỗi `block` rồi dùng `Checkpoint` ở mục 4. Gradient có còn đúng không? Sửa thế nào?

??? success "Lời giải"
    Không. Lần chạy lại rút mask khác, nên gradient được tính cho một hàm khác với hàm đã cho ra loss. Sửa: trong `forward` lưu `torch.get_rng_state()`, trong `backward` bọc phần chạy lại bằng `torch.random.fork_rng()` và gọi `torch.set_rng_state(...)` với trạng thái đã lưu. Trên GPU phải lưu thêm trạng thái của GPU.

    Đặt Dropout **giữa** hai block, ngoài `Checkpoint`, thì không sao, vì nó không bị chạy lại.
