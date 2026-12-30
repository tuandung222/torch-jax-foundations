# B3. Sửa tại chỗ, `detach`, `no_grad`

!!! abstract "Học xong bài này"
    - Đoán được một phép in-place có làm hỏng backward không, trước khi chạy.
    - Hiểu version counter, và vì sao `.data` nguy hiểm.
    - Phân biệt `detach`, `no_grad`, `inference_mode`, `eval`, `requires_grad_(False)`.

    **Cần biết trước:** bài [B2](02-do-thi-autograd.md) mục 1 đến 4, bài [B1](01-tensor.md) mục 2.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. `y = x.exp(); y.mul_(2); y.sum().backward()` có lỗi không? Còn `y = x + 1; y.mul_(2); y.sum().backward()`?
    2. `model.eval()` có tắt việc ghi đồ thị không?

## 1. Chuyện gì có thể hỏng

Phép **in-place** (sửa tại chỗ) ghi đè kết quả lên bộ nhớ của tensor cũ thay vì tạo tensor mới. Trong PyTorch, các phép có tên kết thúc bằng dấu gạch dưới (`mul_`, `add_`, `relu_`) đều là in-place. `x += 1` và `x[i] = v` cũng vậy.

Nhớ lại bài B2: một số nút **giữ lại giá trị** để dùng lúc backward. Nếu giữa chừng có ai ghi đè giá trị đó, backward sẽ tính ra con số sai.

Lấy $y=e^x$ tại $x=1$, nên $y=2.718$. Đạo hàm của $e^x$ là chính nó, nên nút `ExpBackward0` giữ lại $y$. Bây giờ `y.mul_(2)` ghi đè thành $5.437$. Lúc backward, nút đọc ra $5.437$ và tưởng đó là $e^x$. Gradient sai gấp đôi, mà không có dấu hiệu nào.

PyTorch không để chuyện này xảy ra trong im lặng.

## 2. Version counter

Mỗi tensor có một **bộ đếm phiên bản**, bắt đầu từ 0, tăng 1 sau mỗi phép in-place. Khi giữ giá trị, nút ghi lại luôn số phiên bản lúc đó. Khi lấy ra dùng, nó so hai số. Khác nhau thì báo lỗi.

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
y = x.exp()
print("version trước:", y._version)
y.mul_(2)
print("version sau:", y._version)
try:
    y.sum().backward()
except RuntimeError as error:
    print(str(error).split(". Hint")[0])

y = x + 1
y.mul_(2)
y.sum().backward()
print("x + 1 thì chạy được, gradient:", x.grad)
```

```text
version trước: 0
version sau: 1
one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [1]], which is output 0 of Exp, is at version 1; expected version 0 instead
x + 1 thì chạy được, gradient: tensor([2.])
```

Vậy ở câu dự đoán đầu, bản dùng `exp` lỗi, còn bản dùng `x + 1` chạy được, vì phép cộng không giữ lại gì. Quy tắc vì thế không phải là "cấm in-place", mà là:

> In-place chỉ hỏng khi nó ghi đè lên một giá trị mà nút nào đó **đang giữ**.

Muốn đoán trước thì hỏi: phép sinh ra `y` có giữ output không? Các phép **sau** có dùng `y` làm input và giữ lại không? Bảng ở bài [A4](../a-dao-ham/04-vjp-hay-gap.md) mục 5 trả lời được cả hai.

| Phép sinh ra `y` | Giữ lại | Sửa `y` in-place ngay sau đó |
|---|---|---|
| `x + 1`, `x.sum()`, `x @ w` | không giữ output | được |
| `x.exp()`, `x.sigmoid()`, `x.tanh()`, `x.relu()`, `x.softmax(-1)` | output | lỗi |

Đây là lý do `nn.ReLU(inplace=True)` đặt sau lớp tích chập hay lớp tuyến tính thì ổn, còn đặt sau `sigmoid` thì lỗi.

## 3. `detach` dùng chung bộ nhớ, `.data` thì nguy hiểm

`y.detach()` trả về tensor mới **không nối vào đồ thị**, nhưng **dùng chung bộ nhớ** với `y`, và dùng chung cả bộ đếm phiên bản. Vì vậy sửa qua bản detach vẫn bị phát hiện.

`y.data` cũng trả về một tensor dùng chung bộ nhớ, nhưng tensor này có bộ đếm **riêng**. Sửa qua `y.data` thì bộ đếm của `y` không tăng, nên autograd không phát hiện được:

```python
import torch

x = torch.tensor([1.0], requires_grad=True)

y = x.exp()
y.detach().mul_(2)
try:
    y.sum().backward()
except RuntimeError:
    print("sửa qua detach(): bị phát hiện")

y = x.exp()
y.data.mul_(2)
y.sum().backward()
print("sửa qua .data: không báo gì, gradient =", x.grad.item(), "| đúng phải là 2.7183")
```

```text
sửa qua detach(): bị phát hiện
sửa qua .data: không báo gì, gradient = 5.436563491821289 | đúng phải là 2.7183
```

Vì vậy đừng dùng `.data`. Muốn ngắt đồ thị thì `detach()`. Muốn sửa tham số thì dùng `torch.no_grad()` như mục sau.

Cần một bản hoàn toàn độc lập thì `y.detach().clone()`.

## 4. Sửa tham số

Tham số là leaf cần gradient, và PyTorch cấm sửa nó in-place trong lúc đang ghi đồ thị. Nếu cho phép thì `w` sẽ có `grad_fn` và không còn là leaf nữa.

```python
import torch

w = torch.tensor([1.0], requires_grad=True)
try:
    w.sub_(0.1)
except RuntimeError as error:
    print(error)
with torch.no_grad():
    w.sub_(0.1)  # đây là điều optimizer.step() làm
print(w, "| vẫn là leaf:", w.is_leaf)
```

```text
a leaf Variable that requires grad is being used in an in-place operation.
tensor([0.9000], requires_grad=True) | vẫn là leaf: True
```

Một lỗi hay gặp là `w = w - 0.1 * w.grad`. Dòng này tạo **tensor mới** tên `w`. Tensor cũ, cái mà mô hình đang giữ, không đổi gì cả.

## 5. Năm cách "tắt gradient"

Chúng hay bị lẫn, nhưng làm những việc khác nhau:

| Cách | Tác dụng | Dùng khi |
|---|---|---|
| `x.detach()` | cắt **một** tensor khỏi đồ thị | chặn gradient đi vào một nhánh, target network |
| `torch.no_grad()` | mọi phép tính bên trong không ghi đồ thị | đánh giá, cập nhật tham số |
| `torch.inference_mode()` | như trên, bỏ luôn version counter, nhanh hơn một chút | suy luận thuần túy |
| `p.requires_grad_(False)` | tham số này không cần gradient, vẫn cho gradient đi xuyên qua lớp | đóng băng một phần mô hình |
| `model.eval()` | đổi hành vi của Dropout, BatchNorm. **Không** liên quan tới gradient | đánh giá |

Đáp án câu dự đoán thứ hai: **không**. `eval()` mà không có `no_grad()` thì kết quả đúng nhưng vẫn tốn bộ nhớ. `no_grad()` mà không có `eval()` thì Dropout vẫn đang bật, kết quả sai. Đánh giá mô hình cần **cả hai**.

`inference_mode` nghiêm hơn `no_grad`: tensor tạo ra trong đó bị đánh dấu, và autograd không **giữ lại** được nó cho backward. Với `b` tạo trong đó và `w` cần gradient, `b * w` báo lỗi (phép nhân phải giữ `b`), còn `b + w` vẫn chạy.

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
with torch.no_grad():
    a = w * 2
with torch.inference_mode():
    b = w * 2
(a * w).backward()
print("no_grad: dùng lại được,", w.grad)
try:
    (b * w).backward()
except RuntimeError as error:
    print("inference_mode:", str(error).split(".")[0])
```

```text
no_grad: dùng lại được, tensor(2.)
inference_mode: Inference tensors cannot be saved for backward
```

**Đóng băng khác với `no_grad`.** Đóng băng một phần mô hình là đặt `requires_grad_(False)` cho tham số của phần đó. Có hai trường hợp:

- *Phần cần học nằm sau phần đóng băng*, như khi fine-tune chỉ lớp cuối. Input và tham số của phần đóng băng đều không cần gradient, nên đồ thị chỉ bắt đầu từ lớp cuối. Bộ nhớ giảm giống như khi dùng `no_grad()`.
- *Phần cần học nằm trước phần đóng băng*, như soft prompt (vài vector học được, ghép vào trước câu input). Gradient phải đi xuyên qua phần đóng băng mới tới được soft prompt. Nếu bọc phần đóng băng trong `no_grad()` thì đường đi bị cắt, và soft prompt không học được.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. In-place chỉ hỏng khi ghi đè lên giá trị đang được giữ cho backward. Version counter phát hiện chuyện đó.
    2. `detach()` dùng chung bộ nhớ. `.data` cũng vậy nhưng qua mặt được bộ kiểm tra, nên đừng dùng.
    3. Đánh giá mô hình cần cả `model.eval()` và `no_grad()`: hai việc khác nhau.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [B4](04-hook-custom.md).

---

## 6. In-place trên một view

*Chi tiết khó nhất của autograd PyTorch. Ít gặp trong code hằng ngày nhưng có thể được hỏi.*

View dùng chung bộ nhớ với bản gốc. Vậy khi sửa view, đồ thị của **bản gốc** cũng phải đổi:

```python
import torch

x = torch.ones(3, requires_grad=True)
base = x * 1  # x là leaf, không được sửa in-place, nên sửa trên kết quả của một phép
print("trước:", base.grad_fn.name())
base[0].mul_(10)  # sửa qua một view
print("sau:  ", base.grad_fn.name())
base.sum().backward()
print(x.grad)
```

```text
trước: MulBackward0
sau:   torch::autograd::CopySlices
tensor([10.,  1.,  1.])
```

`base.grad_fn` đã đổi thành `CopySlices`, dù ta không gọi phép nào trên `base`. PyTorch biết `base[0]` là view của `base`, nên viết lại lịch sử của `base` thành: "giá trị cũ, trong đó ô 0 được thay bằng kết quả nhân 10". Gradient ở ô 0 vì vậy là 10.

Đây là lý do autograd của PyTorch phức tạp hơn `mini.tape` nhiều: nó phải theo dõi quan hệ giữa view và bản gốc. JAX tránh toàn bộ vấn đề bằng cách cấm sửa mảng. `x[0] = 10` báo lỗi, phải viết `x = x.at[0].set(10)`, tức tạo mảng mới (trong `jit`, XLA thường tối ưu thành sửa tại chỗ).

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"In-place giúp tiết kiệm nhiều bộ nhớ."** Khi huấn luyện, phần lớn bộ nhớ là giá trị phải giữ cho backward, và những thứ đó thì không sửa in-place được. Lợi ích thường nhỏ.
    - **"`x += 1` giống `x = x + 1`."** Với tensor, cái đầu sửa tại chỗ, cái sau tạo tensor mới. Tensor khác đang trỏ tới cùng bộ nhớ sẽ thấy sự khác nhau.
    - **"`detach()` chép dữ liệu."** Không. Muốn chép thì thêm `.clone()`.

## 8. Câu hỏi phỏng vấn

??? question "Gặp lỗi *modified by an inplace operation*, tìm nguyên nhân thế nào?"
    Đọc kỹ thông báo: nó cho biết shape, phép nào sinh ra tensor (`output 0 of Exp`), và version hiện tại so với version cần có. Tìm các phép có gạch dưới, `+=`, gán theo chỉ số trên tensor có shape đó. Bật `torch.autograd.set_detect_anomaly(True)` thì PyTorch in thêm dòng forward đã tạo ra nút bị lỗi. Sửa bằng cách đổi sang bản không in-place, hoặc `clone()` trước khi sửa.

??? question "`detach()` và `clone()` khác nhau thế nào? `x.detach().clone()` và `x.clone().detach()` có như nhau không?"
    `detach` cắt khỏi đồ thị, giữ chung bộ nhớ. `clone` chép bộ nhớ, vẫn nối vào đồ thị (gradient đi qua được). Hai cách viết ghép cho kết quả như nhau, nhưng `detach().clone()` nhẹ hơn một chút vì phép chép không phải ghi vào đồ thị.

??? question "Target network trong RL, hay teacher trong distillation: tắt gradient bằng cách nào?"
    Bọc forward của teacher trong `torch.no_grad()`: không ghi đồ thị nên không tốn bộ nhớ. Dùng `detach()` trên output cũng cho gradient đúng, nhưng đồ thị của teacher vẫn được dựng rồi mới bỏ, nên tốn bộ nhớ lúc forward. Nhớ gọi `teacher.eval()` nữa.

## 9. Bài tập

1. **(Cơ bản)** Đoán lỗi hay không, rồi chạy: (a) `y = x.relu(); y += 1`. (b) `y = x * w; y += 1`. (c) `y = x * w; w2 = w.detach(); w2 += 1`. Mỗi trường hợp gọi `y.sum().backward()`, với `x`, `w` cần gradient.

??? success "Lời giải"
    (a) Lỗi: ReLU giữ output. (b) Không lỗi: phép nhân giữ `x` và `w`, không giữ `y`. (c) Lỗi: `w2` dùng chung bộ nhớ và bộ đếm với `w`, mà `w` đang được giữ để tính gradient cho `x`.

2. **(Trung bình)** Dùng `mini.tape`, chạy lại ví dụ đầu của mục 2. Tìm trong file ba chỗ làm nên cơ chế này.

??? success "Lời giải"
    `SavedTensor.__init__` ghi version lúc giữ; `SavedTensor.unpack` so lại lúc dùng; `Tensor.mul_` tăng bộ đếm. Ngoài ra `detach` truyền `counter=self._counter`, nên hai tensor dùng chung bộ đếm.

    ```python
    from mini import tape

    x = tape.Tensor([1.0], requires_grad=True)
    y = tape.exp(x)
    y.mul_(2.0)
    try:
        y.sum().backward()
    except RuntimeError as error:
        print(error)
    ```

3. **(Khó)** Vì sao `x.sigmoid()` giữ output còn `x.log()` giữ input? Có phép nào giữ gì cũng được không, và khi đó nên chọn gì?

??? success "Lời giải"
    $\sigma'=\sigma(1-\sigma)$ viết gọn theo output, còn $\ln'x=1/x$ viết gọn theo input. ReLU thì cách nào cũng được, vì $x>0$ tương đương $y>0$. PyTorch chọn giữ output: khi phép ReLU chạy in-place, input đã bị ghi đè nên chỉ còn output.
