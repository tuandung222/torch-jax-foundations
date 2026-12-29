# B1. Tensor: một dải số và cách đi trên đó

!!! abstract "Học xong bài này"
    - Giải thích được vì sao chuyển vị một ma trận 1 GB gần như không tốn thời gian.
    - Phân biệt chắc `view`, `reshape`, `permute`, `expand`, `repeat`.
    - Biết khi nào hai tensor dùng chung bộ nhớ, và hậu quả của nó.

    **Cần biết trước:** dùng qua numpy hoặc PyTorch.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. `x` là ma trận 1 GB. `y = x.T` tốn thêm bao nhiêu bộ nhớ?
    2. `x.T.view(-1)` chạy được không? Còn `x.T.reshape(-1)`?

## 1. Bộ nhớ chỉ có một chiều

Bộ nhớ máy tính là một dải ô đánh số 0, 1, 2, ... Không có hàng, không có cột. Ma trận

$$
x=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}
$$

được PyTorch lưu thành dải `1 2 3 4 5 6`. Vậy lúc ta viết `x[1, 2]`, làm sao biết đó là ô số 5?

Cần thêm một mẩu thông tin: **muốn sang hàng kế thì nhảy mấy ô, muốn sang cột kế thì nhảy mấy ô**. Ở đây là 3 và 1. Hai con số này gọi là **stride**:

$$
\text{ô}=1\times3+2\times1=5 .
$$

Vậy một tensor gồm hai phần tách rời:

- **Storage:** dải số thật sự.
- **Thông tin cách đi:** shape, stride, và ô bắt đầu (*offset*).

## 2. Đổi cách đi mà không đụng tới số

Muốn chuyển vị, chỉ cần **đổi chỗ** hai stride: sang hàng kế nhảy 1 ô, sang cột kế nhảy 3 ô. Dải số giữ nguyên.

![Một dải số, hai cách đi: x và x.T dùng chung storage](../assets/b1-stride.svg)

*Cùng một dải sáu ô. `x` đi theo stride (3, 1), `x.T` đi theo stride (1, 3).*

```python
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
for name, t in {
    "x": x,
    "x.T": x.T,
    "x[:, 1]": x[:, 1],
    "x[1]": x[1],
    "x[:, :1].expand(2, 4)": x[:, :1].expand(2, 4),
}.items():
    same = t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    print(f"{name:22} stride={t.stride()} offset={t.storage_offset()} chung bộ nhớ: {same}")
```

```text
x                      stride=(3, 1) offset=0 chung bộ nhớ: True
x.T                    stride=(1, 3) offset=0 chung bộ nhớ: True
x[:, 1]                stride=(3,) offset=1 chung bộ nhớ: True
x[1]                   stride=(1,) offset=3 chung bộ nhớ: True
x[:, :1].expand(2, 4)  stride=(3, 0) offset=0 chung bộ nhớ: True
```

`data_ptr()` là địa chỉ ô đầu tiên của dải số, nên hai địa chỉ bằng nhau nghĩa là cùng một dải. Cả năm dòng đều dùng chung một dải số. Câu dự đoán đầu vì vậy có đáp án: **gần như 0 byte**, chỉ thêm vài con số mô tả cách đi. Những tensor như vậy gọi là **view**.

Dòng cuối có một điều hay: stride bằng **0**. Sang cột kế nhảy 0 ô, tức đọc lại đúng ô cũ. Đó là cách broadcasting hoạt động: một số được "chép" thành bốn mà không chép gì cả.

## 3. Khi nào `view` không chạy được

`view(6)` cần đọc lần lượt cả sáu số với **một** bước nhảy đều. Với `x`, đi hết hàng này là tới ngay hàng kế, nên được. Với `x.T`, thứ tự cần đọc là `1 4 2 5 3 6`, tức các ô `0 3 1 4 2 5`. Không có stride nào đi được như vậy.

```python
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("x liền mạch:", x.is_contiguous(), "| x.T liền mạch:", x.T.is_contiguous())
try:
    x.T.view(-1)
except RuntimeError as error:
    print(error)
flat = x.T.reshape(-1)
print(flat, "chung bộ nhớ:", flat.data_ptr() == x.data_ptr())
```

```text
x liền mạch: True | x.T liền mạch: False
view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
tensor([1, 4, 2, 5, 3, 6]) chung bộ nhớ: False
```

Đáp án câu dự đoán thứ hai: `view` báo lỗi, `reshape` chạy được vì nó tự **chép** ra dải mới khi cần.

| Lệnh | Chép dữ liệu? | Dùng khi |
|---|---|---|
| `view` | không bao giờ, không được thì báo lỗi | muốn chắc chắn không tốn bộ nhớ |
| `reshape` | chỉ khi bắt buộc | không quan tâm có chép hay không |
| `permute`, `transpose`, `.T` | không | đổi thứ tự trục |
| `expand` | không | chép giả bằng stride 0 |
| `repeat` | có | cần sửa từng bản riêng |
| `x[2:5]`, `x[:, 0]` | không | cắt lát |
| `x[[0, 2]]`, `x[mask]` | có | chọn theo danh sách hoặc mask |
| `contiguous()` | chỉ khi chưa liền | cần `view` sau `transpose` |
| `clone()` | luôn chép | cần bản độc lập |

## 4. `reshape` không phải là `transpose`

Đây là lỗi hay gặp nhất khi viết attention. Có tensor cỡ `(batch, token, head * dim)`, cần `(batch, head, token, dim)`. Viết thẳng `x.reshape(batch, head, token, dim)` thì **chạy được, shape đúng, nội dung sai**.

Thử với 1 câu, 2 token, 2 head, mỗi head 2 số. Token đầu là `1 2 3 4`, token sau là `5 6 7 8`:

```python
import torch

x = torch.arange(1, 9).reshape(1, 2, 4)
wrong = x.reshape(1, 2, 2, 2)
right = x.reshape(1, 2, 2, 2).transpose(1, 2)
print("sai, head 0: ", wrong[0, 0].tolist())
print("đúng, head 0:", right[0, 0].tolist())
```

```text
sai, head 0:  [[1, 2], [3, 4]]
đúng, head 0: [[1, 2], [5, 6]]
```

Head 0 phải gồm hai số đầu của **mỗi** token: `[1, 2]` và `[5, 6]`. Bản sai cho head 0 cả token đầu, nên các token bị trộn vào nhau. `reshape` chỉ cắt lại dải số theo thứ tự cũ, còn muốn đổi thứ tự trục thì phải dùng `transpose` hoặc `permute`.

## 5. Dùng chung bộ nhớ thì có hậu quả gì

**Sửa view là sửa bản gốc.** `x[0] = 0` hay `x.T.mul_(2)` đều đổi `x`. Autograd cũng phải tính tới điều này, bài [B3](03-in-place.md) nói kỹ.

**Giữ một lát nhỏ là giữ cả dải lớn.** `first = hidden[:, 0]` trông nhỏ, nhưng nó trỏ vào storage của cả `hidden`, nên bộ nhớ không được trả lại. `torch.save` một lát cũng ghi cả storage ra đĩa. Cần giữ riêng thì gọi `.clone()`. (`io.BytesIO()` ở dưới là một file nằm trong RAM, dùng để đo dung lượng.)

```python
import io

import torch

big = torch.zeros(1000, 1000)
for name, t in {"lát": big[:1], "bản chép": big[:1].clone()}.items():
    buffer = io.BytesIO()
    torch.save(t, buffer)
    print(name, "lưu ra", round(len(buffer.getvalue()) / 1000), "KB")
```

```text
lát lưu ra 4002 KB
bản chép lưu ra 6 KB
```

**`expand` rồi ghi thì hỏng.** Bốn cột dùng chung một ô, ghi vào một cột là đổi cả bốn: `y[:, 0] = 7` chạy êm và đổi mọi cột. PyTorch chỉ báo lỗi khi một lệnh ghi nhiều lần vào cùng một ô, như `y.add_(1)`. Cần ghi thì dùng `repeat` hoặc `.clone()`.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Tensor là một dải số cộng với cách đi trên đó: shape, stride, offset.
    2. Chuyển vị, cắt lát, broadcast chỉ đổi cách đi. `view` cần các trục được gộp đi đều một bước (tensor liền mạch thì luôn được), `reshape` tự chép khi cần.
    3. `reshape` không đổi thứ tự trục. Muốn đổi thứ tự thì `transpose` hoặc `permute`.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [B2](02-do-thi-autograd.md).

---

## 6. Stride và tốc độ

*Hay được hỏi ở vị trí thiên về hiệu năng.*

CPU không đọc từng số. Nó kéo về cả một cụm ô liền nhau (thường 64 byte, bằng 16 số float32), gọi là *cache line*. Đi theo stride 1 thì mỗi lần kéo dùng được cả 16 số. Đi theo stride 1000 thì mỗi lần kéo chỉ dùng một số rồi bỏ.

Vì vậy cộng theo hàng và cộng theo cột của một ma trận lớn có thể chênh nhau nhiều lần, dù số phép cộng như nhau. Các thư viện lớn đã chia khối để giảm chuyện này, nên khi đo trên PyTorch mức chênh thường nhỏ hơn lý thuyết.

Với ảnh, có hai cách xếp: `NCHW` để các pixel của cùng một kênh cạnh nhau, `NHWC` để các kênh của cùng một pixel cạnh nhau. Nhiều phép tích chập trên GPU chạy nhanh hơn với kiểu thứ hai, và `x.to(memory_format=torch.channels_last)` đổi **stride** chứ không đổi shape.

**Còn JAX?** Mảng JAX không cho người dùng thấy stride và không có khái niệm view. `x.T` trong JAX, về mặt ngữ nghĩa, là một mảng mới. Việc có chép thật hay không, xếp bộ nhớ thế nào, là do XLA quyết định. XLA là chương trình tối ưu và dịch code của JAX sang lệnh máy, bài [C3](../c-jax/03-jit.md) nói tới. Đổi lại, giữa các mảng JAX không có chuyện sửa chỗ này mà chỗ kia đổi theo. Ngoại lệ duy nhất cần nhớ nằm ở ranh giới với numpy: trên CPU, `jax.device_put(a)` có thể dùng chung bộ nhớ với mảng numpy `a`, nên sửa `a` sau đó thì mảng JAX đổi theo. `jnp.array(a)` thì luôn chép.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"`reshape` luôn trả về view."** Không chắc. Vì vậy đừng viết code dựa vào việc sửa kết quả của `reshape` sẽ đổi bản gốc.
    - **"`contiguous()` làm tensor nhanh hơn."** Nó chép dữ liệu. Chỉ nên gọi khi cần `view`, hoặc khi đọc đi đọc lại nhiều lần.
    - **"Cắt lát rồi `del` tensor lớn thì trả lại bộ nhớ."** Lát còn sống thì storage còn sống.

## 8. Câu hỏi phỏng vấn

??? question "`view` và `reshape` khác nhau thế nào?"
    Cả hai đổi shape theo thứ tự đọc hiện tại. `view` bảo đảm dùng chung bộ nhớ, và báo lỗi khi stride hiện tại không cho phép. `reshape` thử làm như `view`, không được thì chép. Ví dụ gây khác biệt là sau `transpose`. Câu hỏi tiếp theo thường là "vì sao không luôn dùng `reshape`": vì đôi khi ta muốn được báo lỗi thay vì âm thầm chép một tensor lớn.

??? question "`expand` và `repeat` khác nhau thế nào?"
    `expand` đặt stride bằng 0 ở trục được kéo ra, không tốn bộ nhớ, và chỉ kéo được trục cỡ 1. `repeat` chép thật. Backward của cả hai đều là cộng dọc theo trục đã kéo.

??? question "Tensor `(N, 1)` trừ tensor `(N,)` cho shape gì?"
    `(N, N)`. Shape `(N,)` được hiểu là `(1, N)`, rồi cả hai cùng được kéo ra. Tự viết `((pred - y) ** 2).mean()` thì không có thông báo nào, `F.mse_loss` thì chỉ in một `UserWarning` rồi chạy tiếp. Loss vẫn là một số, và mô hình học ra trung bình của target. Đây là lỗi thầm lặng nổi tiếng nhất, nên kiểm tra shape trước khi trừ.

## 9. Bài tập

1. **(Cơ bản)** `x` có shape $(2,3,4)$, liền mạch. Stride là gì? Sau `x.permute(2, 0, 1)` thì shape và stride là gì?

??? success "Lời giải"
    Stride là $(12,4,1)$. Sau `permute`: shape $(4,2,3)$, stride $(1,12,4)$. Quy tắc: `permute` hoán vị cả hai danh sách theo cùng một cách.

2. **(Trung bình)** Dùng `as_strided` lấy mọi cửa sổ dài 3 của dải `0..5`, không chép dữ liệu.

??? success "Lời giải"
    Có 4 cửa sổ. Sang cửa sổ kế nhảy 1 ô, sang phần tử kế cũng nhảy 1 ô:

    ```python
    import torch

    x = torch.arange(6)
    print(x.as_strided((4, 3), (1, 1)))  # giống x.unfold(0, 3, 1)
    ```

    Các cửa sổ chồng lên nhau trong bộ nhớ, nên tuyệt đối không ghi vào kết quả này.

3. **(Khó)** Một tensor shape $(2,3)$ có stride $(3,1)$. `view(3,2)` được không? Cho ví dụ tensor shape $(2,3)$ mà `view(6)` thì lỗi nhưng `view(2,3,1)` thì được.

??? success "Lời giải"
    Được, vì dải liền mạch. Ví dụ thứ hai: `y = torch.arange(6).reshape(3, 2).T`, shape $(2,3)$, stride $(1,2)$. `y.view(6)` cần đi các ô `0 2 4 1 3 5`, không có stride nào đi được. `y.view(2,3,1)` chỉ thêm một trục cỡ 1 nên không cần gộp trục nào.
