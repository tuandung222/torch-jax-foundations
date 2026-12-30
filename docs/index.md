# Bài 0. Một phép tính, hai thư viện

!!! abstract "Repo này để làm gì"
    Ôn PyTorch và JAX cho phỏng vấn bằng cách **tìm hiểu cơ chế bên trong**: đồ thị tính toán được dựng thế nào, gradient chạy ngược ra sao, `jit` thật ra làm gì. Hiểu cơ chế rồi thì phần lớn câu hỏi phỏng vấn tự trả lời được, không cần học thuộc.

    Repo có hai thư viện thu nhỏ, viết từ đầu bằng numpy, đọc hết được trong một buổi:

    - `src/mini/tape.py`: autograd (phần tính gradient tự động) kiểu PyTorch, khoảng 300 dòng.
    - `src/mini/trace.py`: JAX thu nhỏ, có `jvp`, `vmap`, `jit`, `grad`, khoảng 500 dòng.

## 1. Bắt đầu từ một phép tính nhỏ

Cho $a=2$, $b=3$ và $d=a\times b+a$. Vậy $d=8$. Câu hỏi: $a$ tăng một chút thì $d$ tăng bao nhiêu? Với $b$ thì sao?

Phép tính đủ nhỏ để làm bằng tay. $d=a(b+1)$, nên đạo hàm theo $a$ là $b+1=4$, còn theo $b$ là $a=2$. Bây giờ hỏi hai thư viện.

```python
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
d = a * b + a
d.backward()
print(d.item(), a.grad.item(), b.grad.item())
```

```text
8.0 4.0 2.0
```

```python
import jax


def f(a, b):
    return a * b + a


print(f(2.0, 3.0), jax.grad(f)(2.0, 3.0), jax.grad(f, argnums=1)(2.0, 3.0))
```

```text
8.0 4.0 2.0
```

Cùng đáp số, nhưng cách viết khác nhau, vì hai thư viện được thiết kế khác nhau:

| | PyTorch | JAX |
|---|---|---|
| Gradient gắn với | một **tensor**: `d.backward()`, kết quả nằm trong `a.grad` | một **hàm**: `jax.grad(f)` trả về hàm mới |
| Đồ thị được dựng | trong lúc phép tính chạy | khi JAX gọi hàm `f` với một input đặc biệt, có khả năng ghi lại mọi phép tính áp lên nó |
| Trạng thái | tensor nhớ gradient, optimizer sửa tham số tại chỗ | không có gì bị sửa, mọi thứ là input và output |

Gần như mọi khác biệt giữa hai thư viện đều bắt nguồn từ bảng này.

## 2. Nhìn vào bên trong

PyTorch để lại dấu vết trên chính tensor `d`. Mỗi kết quả trỏ tới phép tính đã sinh ra nó:

```python
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
d = a * b + a


def show(node, depth=0):
    print("    " * depth + type(node).__name__)
    for parent, _ in node.next_functions:
        show(parent, depth + 1)


show(d.grad_fn)
```

```text
AddBackward0
    MulBackward0
        AccumulateGrad
        AccumulateGrad
    AccumulateGrad
```

Đọc từ trên xuống: `d` do một phép cộng sinh ra. Phép cộng đó lấy input từ một phép nhân và từ `a`. `AccumulateGrad` là điểm cuối, nơi gradient được cộng vào `.grad`: hai dòng thụt sâu là của `a` và `b` trong phép nhân, dòng cuối là của `a` trong phép cộng. Đây là **đồ thị tính toán**, và `backward()` đi đúng theo các mũi tên này.

JAX thì viết cả hàm ra thành một chương trình nhỏ, gọi là **jaxpr**:

```python
import jax

print(jax.make_jaxpr(lambda a, b: a * b + a)(2.0, 3.0))
```

```text
{ lambda ; a:f32[] b:f32[]. let c:f32[] = mul a b; d:f32[] = add c a in (d,) }
```

Đọc từ trái sang: trước `let` là các input, sau `let` là từng phép tính, sau `in` là output. Vậy đây vẫn là hai phép tính đó: nhân `a` với `b` được `c`, cộng `c` với `a` được `d`. Chữ `f32[]` nghĩa là một số kiểu float32.

Khi đã biết hàm gồm những phép tính nào, JAX có thể **làm lại chúng theo cách khác**: `grad` tính thêm đạo hàm, `vmap` tính cho cả một batch, `jit` biên dịch cả chương trình cho chạy nhanh.

## 3. Đi theo đường nào

| Phần | Nội dung | Vì sao cần |
|---|---|---|
| [A. Đạo hàm và đồ thị](a-dao-ham/01-do-thi.md) | chain rule trên đồ thị, forward và reverse mode, tự viết autograd | nền chung cho cả hai thư viện |
| [B. PyTorch từ bên trong](b-torch/01-tensor.md) | stride, `grad_fn`, in-place, hook, dispatcher, `torch.compile` | hay bị hỏi nhất |
| [C. JAX từ bên trong](c-jax/01-ham-thuan.md) | trace, `jit`, `grad`, `vmap`, tự viết JAX thu nhỏ | câu hỏi đào sâu về trace và biến đổi hàm |
| [D. So sánh và tình huống](d-so-sanh/01-cung-mot-mang.md) | attention ở hai thư viện, tìm lỗi, bộ nhớ, nhiều GPU | câu hỏi tình huống |
| [E. Phỏng vấn](e-phong-van/01-cau-hoi-nhanh.md) | câu hỏi nhanh, bài code trực tiếp, phỏng vấn thử | tập nói và tập viết |

Tùy thời gian còn lại:

| Còn | Đọc | Làm |
|---|---|---|
| 2 ngày | A1, A2 (mục 1, 2), A3, A4 (mục 1 và 3), B1 (mục 1 đến 3), B2, B3, C1 (mục 2 và 4), C2, C3, D2 | mục "Câu hỏi phỏng vấn" cuối mỗi bài đó, rồi [E1](e-phong-van/01-cau-hoi-nhanh.md) |
| 1 tuần | hết A, B, C1 đến C5, C7 (mục 1), D1, D2 | thêm nửa số bài ở [E2](e-phong-van/02-bai-code.md), buổi 1 hoặc buổi 2 ở [E3](e-phong-van/03-phong-van-thu.md) |
| 2 tuần | tất cả | tự viết lại `mini.tape` không nhìn, làm hết E2 và E3 |

Nếu chỉ phỏng vấn về PyTorch thì bỏ phần C, nhưng nên đọc C2: nó làm rõ vì sao `torch.compile` khó.

## 4. Cách trả lời một câu hỏi về cơ chế

Lấy câu quen thuộc: *"`loss.backward()` làm gì?"*. Câu trả lời tốt có ba tầng, và nên dừng sau mỗi tầng để người hỏi chọn đi tiếp hay không.

1. **Một câu.** Nó đi ngược đồ thị từ loss về các tham số, và cộng gradient vào `.grad` của từng tham số.
2. **Cơ chế.** Mỗi tensor sinh ra từ phép tính đều có `grad_fn`, trỏ tới các nút trước nó. Engine (phần của PyTorch lo việc đi ngược) đếm mỗi nút sẽ nhận gradient từ mấy nơi, và chỉ chạy một nút khi đã nhận đủ. Mỗi nút nhận gradient của output, dùng các giá trị đã lưu lúc forward, rồi trả gradient cho input.
3. **Hệ quả thực tế.** Vì là cộng dồn nên phải `zero_grad()`. Vì phải lưu giá trị trung gian nên huấn luyện tốn bộ nhớ hơn suy luận. Các giá trị đó bị giải phóng sau khi chạy, nên gọi `backward()` lần hai thì báo lỗi.

Tầng 1 thường không khó. Repo này tập trung vào tầng 2, vì có tầng 2 thì tầng 3 tự suy ra.

!!! tip "Cách đọc một bài"
    Mỗi bài mở đầu bằng vài câu **dự đoán**. Hãy viết câu trả lời ra trước khi đọc tiếp, sai cũng được. Mỗi đoạn code đều chạy được độc lập. Đoạn nào có `from mini import ...` thì cần tải repo về và chạy `uv sync` một lần. Phần kết quả in bên dưới là kết quả thật với `torch 2.16.0` và `jax 0.12.2`. Phiên bản khác có thể in hơi khác.
