# B2. Đồ thị của autograd

!!! abstract "Học xong bài này"
    - Kể được chuyện gì xảy ra từ lúc gọi một phép tính tới lúc `backward()` xong.
    - Giải thích được leaf, `grad_fn`, `retain_graph`, `create_graph`, và lỗi "backward lần hai".
    - Nhận ra rò rỉ bộ nhớ do giữ đồ thị.

    **Cần biết trước:** bài [A3](../a-dao-ham/03-tu-viet-autograd.md).

    **Cách đọc:** mục 1 đến 6 là phần chính. Mục 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. `y = x * 2` rồi `z = y.sum(); z.backward()`. `x.grad` có giá trị. Còn `y.grad`?
    2. Gọi `z.backward()` hai lần liên tiếp thì lỗi. Còn với `z = (x + 1).sum()` thì sao?

## 1. Lúc forward: mỗi phép để lại một nút

Khi chạy `c = a * b`, với `a` và `b` đều cần gradient (`requires_grad=True`), PyTorch làm thêm ba việc ngoài phép nhân:

1. Tạo nút `MulBackward0`.
2. Cho nút đó **giữ lại** `a` và `b`, vì công thức gradient cần chúng.
3. Nối nút với nơi mà gradient phải đi tiếp: `next_functions`.

Rồi gắn nút vào kết quả: `c.grad_fn`. Tensor không cần gradient thì không có gì được ghi.

```python
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a * b
print("nút:", c.grad_fn.name())
print("giữ lại:", c.grad_fn._saved_self.item(), c.grad_fn._saved_other.item())
print("đi tiếp:", [node.name().split("::")[-1] for node, _ in c.grad_fn.next_functions])

d = c + a
print("phép cộng giữ lại:", [name for name in dir(d.grad_fn) if name.startswith("_saved")])
```

```text
nút: MulBackward0
giữ lại: 2.0 3.0
đi tiếp: ['AccumulateGrad', 'AccumulateGrad']
phép cộng giữ lại: ['_saved_alpha']
```

PyTorch gọi input thứ nhất là `self`, input thứ hai là `other`. Vì vậy `_saved_self` là giá trị của `a`, còn `_saved_other` là giá trị của `b`.

`AddBackward0` chỉ giữ hệ số `alpha` (vì `torch.add` có dạng $a+\alpha b$), không giữ tensor nào. Đúng như bảng ở bài [A4](../a-dao-ham/04-vjp-hay-gap.md).

## 2. Leaf và phần còn lại

**Leaf** là tensor không sinh ra từ phép tính nào được ghi, chẳng hạn tham số của mô hình. Nó không có `grad_fn`. Thay vào đó, cạnh dẫn tới nó kết thúc ở một nút đặc biệt là `AccumulateGrad`, và việc duy nhất của nút này là cộng gradient vào `.grad`.

Tensor trung gian thì có `grad_fn`, gradient đi **xuyên qua** nó rồi biến mất. Đó là đáp án câu dự đoán đầu: `y.grad` là `None`. Lý do là bộ nhớ: mạng có hàng nghìn tensor trung gian, giữ hết gradient của chúng thì quá tốn, mà hiếm khi cần. Muốn xem thì gọi `y.retain_grad()` trước khi backward.

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 2
y.retain_grad()
z = y.sum()
z.backward()
print("x là leaf:", x.is_leaf, x.grad, "| y là leaf:", y.is_leaf, y.grad)

w = torch.randn(3, requires_grad=True).double()  # một cái bẫy hay gặp
print("w là leaf:", w.is_leaf)
```

```text
x là leaf: True tensor([2., 2.]) | y là leaf: False tensor([1., 1.])
w là leaf: False
```

Dòng cuối là một lỗi hay gặp trong code thật. `.double()` hay `.to("cuda")` cũng là một phép tính được ghi lại, nên `w` là kết quả của phép tính đó, không phải leaf. Leaf ở đây là tensor do `torch.randn` tạo ra, mà không biến nào giữ nó. Hậu quả là `w.grad` luôn là `None`, và optimizer từ chối nhận `w` (`can't optimize a non-leaf Tensor`).

Cách đúng là chọn kiểu số và thiết bị ngay lúc tạo tensor, để không còn phép tính nào phía sau: `torch.randn(3, device="cuda", requires_grad=True)`.

## 3. Lúc backward: engine đi thế nào

`loss.backward()` giao việc cho một engine viết bằng C++. Nó làm hai lượt:

1. **Đếm.** Đi một vòng từ `loss.grad_fn`, đếm xem mỗi nút sẽ nhận gradient từ mấy nơi.
2. **Chạy.** Một nút được cho vào hàng đợi khi đã nhận **đủ**. Engine lấy nút ra, gọi nó với tổng gradient đã nhận, rồi gửi kết quả cho các nút kế tiếp.

`run_backward` trong `mini.tape` viết lại đúng hai lượt này, trong khoảng 30 dòng Python. Nên đọc nó song song với mục này.

Khi nhiều nút cùng sẵn sàng, nút được tạo **sau** ở forward chạy **trước**. Riêng `AccumulateGrad` được ưu tiên cao nhất.

Engine có thể làm nhiều việc cùng lúc. Mỗi dòng công việc chạy song song trong cùng một chương trình gọi là một *luồng* (*thread*). Mỗi GPU có một luồng riêng để chạy backward của nó. Phần backward trên CPU thì chạy ngay trong luồng đã gọi `backward()`.

## 4. Vì sao backward lần hai thì lỗi

Chạy xong một nút, engine **xóa ngay** các giá trị nó đã giữ, để trả lại bộ nhớ càng sớm càng tốt. Đồ thị vẫn còn nhưng rỗng ruột, nên lần hai không có gì để tính:

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
z = (x * x).sum()
z.backward()
try:
    z.backward()
except RuntimeError as error:
    print(str(error).split(". ")[0])

x.grad = None
z = (x + 1).sum()  # phép cộng không giữ lại gì
z.backward()
z.backward()
print("chạy được hai lần, gradient cộng dồn:", x.grad)
```

```text
Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)
chạy được hai lần, gradient cộng dồn: tensor([2., 2.])
```

Phần sau là đáp án câu dự đoán thứ hai: `(x + 1).sum()` chạy hai lần **không lỗi**, vì không có giá trị nào bị xóa. Điều này cho thấy lỗi kia không phải là "không được gọi hai lần", mà là "thứ cần dùng đã bị xóa".

Cách xử lý, theo thứ tự nên nghĩ tới:

1. Có thật cần gọi hai lần không? Thường thì cộng hai loss lại rồi backward một lần là đủ, và nhanh hơn.
2. Có đang vô tình dùng lại đồ thị của bước trước không? RNN giữ `hidden` qua các batch mà quên `detach()` là trường hợp kinh điển.
3. Nếu thật sự cần thì `backward(retain_graph=True)`.

## 5. `.grad` cộng dồn, và vì sao thiết kế như vậy

`AccumulateGrad` **cộng** chứ không ghi đè. Lý do kỹ thuật: tham số dùng ở nhiều nơi phải gom gradient (bài A1). Lý do tiện dụng: gradient accumulation, tức chia một batch lớn thành nhiều phần nhỏ rồi backward từng phần.

Cái giá là phải nhớ `optimizer.zero_grad()`. Từ PyTorch 2.0, lệnh này mặc định đặt `.grad` thành `None` thay vì số 0. Có hai khác biệt đáng biết: tiết kiệm bộ nhớ, và tham số **không nhận gradient** ở bước này sẽ được optimizer bỏ qua hẳn. Với số 0 thì Adam vẫn cập nhật nó bằng momentum cũ, và weight decay vẫn tác động.

## 6. Giữ đồ thị là giữ bộ nhớ

Đồ thị còn sống chừng nào còn tensor trỏ tới nó. Lỗi rò rỉ bộ nhớ phổ biến nhất là cộng dồn loss để ghi log mà quên tách loss khỏi đồ thị, như dòng `total = total + loss` dưới đây. Hàm `depth` bắt đầu từ nút cuối, mỗi lần lùi về một nút đứng trước (theo nhánh đầu tiên), và đếm số nút đã đi qua:

```python
import torch

w = torch.ones(1000, requires_grad=True)


def depth(node):
    count = 0
    while node is not None:
        count, node = count + 1, node.next_functions[0][0] if node.next_functions else None
    return count


total = 0
for _ in range(100):
    loss = (w * w).sum()
    total = total + loss  # đáng lẽ là loss.item()
print("đồ thị sau 100 bước sâu", depth(total.grad_fn), "nút")
```

```text
đồ thị sau 100 bước sâu 103 nút
```

103 nút gồm 100 phép cộng vào `total`, rồi một `sum`, một phép nhân và một `AccumulateGrad` của bước đầu tiên. `total` nối 100 đồ thị lại, nên không đồ thị nào được giải phóng. Dấu hiệu nhận ra: bộ nhớ GPU tăng sau **mỗi** bước, không phải tăng rồi đứng yên.

Tăng nhanh hay chậm tùy `loss` đã qua backward chưa:

- **Chưa backward** (vòng đánh giá quên `no_grad`, gom output vào list): toàn bộ activation của mọi bước bị giữ, bộ nhớ hết rất nhanh.
- **Đã backward:** activation đã được trả lại, chỉ còn các nút rỗng và các số loss, nên rò rỉ rất chậm và khó để ý hơn.

Sửa bằng `loss.item()` hoặc `loss.detach()`.

`.item()` còn một điểm cần biết: với GPU, nó bắt CPU **đợi** GPU tính xong, nên gọi ở mỗi bước sẽ làm chậm. Gom `loss.detach()` lại rồi in sau mỗi 100 bước thì tốt hơn.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Mỗi phép tạo một nút, giữ lại giá trị cần thiết, và nối tới các nút trước. Leaf kết thúc ở `AccumulateGrad`.
    2. Engine đếm rồi mới chạy: nút nào nhận đủ gradient thì chạy, chạy xong thì xóa giá trị đã giữ.
    3. Còn tensor nối với đồ thị thì đồ thị còn sống. Ghi log thì dùng `.item()` hoặc `.detach()`.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [B3](03-in-place.md).

---

## 7. `create_graph`: đạo hàm của đạo hàm

*Cần cho gradient penalty, meta-learning, và bài C6.*

Lúc backward, bản thân các phép tính gradient cũng là phép tính trên tensor. Bình thường PyTorch không ghi lại chúng. Với `create_graph=True`, nó ghi, nên gradient cũng có `grad_fn` và lấy đạo hàm tiếp được.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x**3
(first,) = torch.autograd.grad(y, x, create_graph=True)  # 3x^2 = 27
(second,) = torch.autograd.grad(first, x)  # 6x = 18
print(first.item(), second.item(), "| nút của đạo hàm bậc nhất:", first.grad_fn.name())
```

```text
27.0 18.0 | nút của đạo hàm bậc nhất: MulBackward0
```

`torch.autograd.grad` khác `backward` ở chỗ nó **trả về** gradient thay vì cộng vào `.grad`. Khi cần đạo hàm bậc hai thì nên dùng `autograd.grad`. Nếu gọi `backward(create_graph=True)` thì tham số giữ `.grad`, `.grad` giữ đồ thị, và đồ thị lại giữ chính tham số đó. Ba thứ giữ nhau thành một vòng, nên bộ nhớ khó được trả lại.

Trong `mini.tape`, điều này chạy được nhờ các hàm backward viết bằng chính `Tensor`, và `run_backward` chỉ tắt việc ghi khi `create_graph=False`.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"`backward()` cập nhật tham số."** Nó chỉ tính gradient. `optimizer.step()` mới sửa tham số.
    - **"Đồ thị chứa các phép tính forward."** Các nút là phép tính **backward**. Forward đã chạy xong, chỉ để lại giá trị cần thiết.
    - **"`retain_graph=True` là cách sửa lỗi backward lần hai."** Trong vòng lặp RNN có `optimizer.step()`, nó thường chỉ đổi lỗi này thành lỗi *modified by an inplace operation*, vì trọng số đã bị sửa. Nếu không có bước cập nhật ở giữa thì mỗi bước đi ngược lại toàn bộ lịch sử, càng ngày càng chậm. Cách đúng là `hidden = hidden.detach()` sau mỗi bước.

## 9. Câu hỏi phỏng vấn

??? question "`loss.backward()` làm gì? Nói chi tiết."
    Xem mẫu ba tầng ở [bài 0](../index.md), mục 4. Ý cần có: đi từ `loss.grad_fn`, đếm số nơi mỗi nút còn chờ, chạy nút khi đủ, mỗi nút tính VJP từ giá trị đã lưu rồi xóa giá trị đó, `AccumulateGrad` cộng vào `.grad` của leaf.

??? question "Làm sao huấn luyện với batch lớn hơn bộ nhớ cho phép?"
    Gradient accumulation: chia batch thành $k$ phần, với mỗi phần chạy forward và backward, rồi mới `step()` và `zero_grad()`. Phải chia loss cho $k$ nếu loss là trung bình, để gradient bằng đúng batch lớn. Bộ nhớ activation chỉ còn của một phần. Hai điểm cần nói thêm: BatchNorm vẫn thấy batch nhỏ nên kết quả không trùng hẳn, và với DDP nên dùng `no_sync()` ở các phần không phải phần cuối.

??? question "Tham số có `.grad` là `None` sau backward. Có thể do đâu?"
    (1) Nó không nằm trên đường tới loss: nhánh không chạy, hoặc quên dùng. (2) Có `detach()`, `.item()`, chuyển qua numpy, hoặc `no_grad` ở giữa làm đứt đồ thị. (3) Nó không phải leaf, như ví dụ `.to("cuda")` ở mục 2. (4) `requires_grad=False`. Cách dò: in `loss.grad_fn`, rồi đi theo `next_functions` xem đứt ở đâu.

## 10. Bài tập

1. **(Cơ bản)** Viết hàm in cây `grad_fn` cho `loss = F.mse_loss(torch.nn.Linear(3, 1)(x), y)`. Có mấy nút `AccumulateGrad`?

??? success "Lời giải"
    Dùng lại hàm `show` ở bài 0, thêm `if node is None: return` ở đầu hàm. Có hai nút `AccumulateGrad`: cho `weight` và `bias`. `x` và `y` không cần gradient nên cạnh dẫn tới chúng là `None`.

2. **(Trung bình)** Hai loss dùng chung một encoder: `l1` và `l2`. So sánh `(l1 + l2).backward()` với `l1.backward(retain_graph=True); l2.backward()`.

??? success "Lời giải"
    Gradient như nhau (trừ sai số làm tròn). Cách đầu đi qua encoder một lần, vì engine đợi đủ gradient từ hai nhánh rồi mới đi tiếp. Cách sau đi qua encoder hai lần và phải giữ đồ thị lâu hơn. Chỉ dùng cách sau khi cần xử lý gradient của từng loss riêng.

3. **(Khó)** Đọc `run_backward` trong `mini.tape`. Vì sao phải đếm **chỉ trên phần đồ thị tới được từ loss**, thay vì đếm sẵn số lần mỗi tensor được dùng lúc forward?

??? success "Lời giải"
    Vì có thể có phần đồ thị không dẫn tới loss này. Ví dụ `h` được dùng cho `l1` và `l2`, nhưng ta chỉ gọi `l1.backward()`. Nếu đếm lúc forward thì `h` chờ hai gradient, chỉ nhận một, và không bao giờ chạy. Đếm từ `l1` thì `h` chỉ chờ một.
