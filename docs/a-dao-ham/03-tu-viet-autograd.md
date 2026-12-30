# A3. Tự viết autograd

!!! abstract "Học xong bài này"
    - Viết được một autograd chạy đúng trong khoảng 40 dòng, không nhìn tài liệu. Đây là đề rất hay gặp khi phỏng vấn.
    - Biết ba chỗ người ta hay viết sai, và nhìn triệu chứng đoán ra lỗi.
    - Đọc hiểu `mini.tape`, bản đầy đủ hơn mà phần B dùng lại.

    **Cần biết trước:** bài [A1](01-do-thi.md) và [A2](02-forward-reverse.md) mục 1.

    **Cách đọc:** mở trình soạn thảo và gõ theo. Mục 1 đến 4 là phần chính, mục 5 giới thiệu `mini.tape`.

!!! predict "Dự đoán trước khi đọc"
    1. Trong hàm backward của phép cộng, viết `a.grad = g` thay vì `a.grad += g`. Biểu thức nào vẫn đúng, biểu thức nào sai?
    2. Ma trận $4\times3$ cộng với vector 3 phần tử. Gradient của vector đó phải có shape gì?

## 1. Cần nhớ gì ở mỗi kết quả

Theo bài A1, muốn đi ngược thì mỗi kết quả phải biết hai điều: nó sinh ra **từ những ai**, và **làm sao gửi gradient về** cho họ. Vậy một lớp chỉ cần bốn thứ:

- `data`: giá trị.
- `grad`: gradient gom được tới lúc này, bắt đầu từ 0.
- `parents`: các input đã sinh ra nó.
- `send`: một hàm, nhận gradient của chính nó rồi cộng phần tương ứng vào từng input.

## 2. Bản cho số

Python coi `a + b` là cách viết gọn của `a.__add__(b)`, và `a * b` là `a.__mul__(b)`. Tự viết hai hàm đó thì ta quyết định được dấu `+` và `*` làm gì. Hãy đọc đoạn dưới theo thứ tự: `__init__`, `__add__`, rồi `backward`.

```python
class Value:
    def __init__(self, data, parents=(), send=lambda grad: None):
        self.data, self.grad = data, 0.0
        self.parents, self.send = parents, send

    def __add__(self, other):
        def send(grad):
            self.grad += grad  # đạo hàm cục bộ là 1
            other.grad += grad

        return Value(self.data + other.data, (self, other), send)

    def __mul__(self, other):
        def send(grad):
            self.grad += grad * other.data
            other.grad += grad * self.data

        return Value(self.data * other.data, (self, other), send)

    def backward(self):
        order, seen = [], set()

        def visit(node):  # xếp input trước, output sau
            if node not in seen:
                seen.add(node)
                for parent in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            node.send(node.grad)


a, b = Value(2.0), Value(3.0)
d = a * b + a
d.backward()
print(d.data, a.grad, b.grad)
```

```text
8.0 4.0 2.0
```

Đúng $8$, $4$, $2$. Vài điểm đáng để ý:

- Hàm `send` nằm **bên trong** `__mul__`, nên nó nhớ được `self` và `other` của đúng lần gọi đó. Hàm mang theo biến như vậy có tên là *closure*. Nhớ `self.data` và `other.data` ở đây chính là "lưu giá trị trung gian" mà bài A2 nói tới.
- `visit` đưa một nút vào `order` sau khi mọi input của nó đã vào. Đi ngược danh sách đó thì mỗi nút chỉ chạy khi mọi nơi dùng nó đã chạy xong.

## 3. Ba lỗi hay gặp

**Lỗi 1: dùng `=` thay vì `+=`.** Biểu thức mà mỗi biến chỉ dùng một lần, như $a\times b$, vẫn cho kết quả đúng. Chỉ khi có biến dùng hai lần mới lộ ra. Với $d=ab+a$, gradient của $a$ sẽ là $3$ hoặc $1$, tùy nơi nào ghi sau, thay vì $4$. Đó là đáp án câu dự đoán đầu. Vì vậy khi kiểm tra, **luôn thử một biểu thức có biến dùng lại**, chẳng hạn $x\times x$.

**Lỗi 2: quên xếp thứ tự.** Nếu gọi đệ quy `parent.backward()` ngay khi gửi xong thì nút dùng chung sẽ chạy nhiều lần, có khi với gradient chưa đủ. Kết quả sai hoặc chậm theo cấp số nhân.

**Lỗi 3: quên xóa `.grad` giữa hai lần `backward`.** Gradient của lần trước còn nguyên và bị cộng dồn. Trong bản trên, `backward` lần hai còn sai nặng hơn, vì `grad` của các nút giữa cũng chưa về 0. PyTorch tránh chuyện đó bằng cách không lưu gradient của nút giữa vào `.grad`.

## 4. Từ số sang mảng: chuyện broadcasting

Đổi `data` thành mảng numpy thì hầu hết công thức giữ nguyên. Chỉ có một chỗ mới: **broadcasting**.

Nhắc lại quy tắc: so hai shape từ **phải sang trái**. Mỗi cặp trục phải bằng nhau, hoặc một bên bằng 1, hoặc một bên không có. Bên bằng 1 hoặc không có thì được chép ra cho đủ.

Lấy $h=X+b$, với $X$ cỡ $4\times3$ và $b$ có 3 phần tử. Numpy tự chép $b$ thành 4 hàng giống nhau rồi cộng. Kết quả cỡ $4\times3$, nên gradient đi về cũng cỡ $4\times3$. Nhưng $b$ chỉ có 3 phần tử.

Chép ra nghĩa là **dùng nhiều lần**. Phần tử $b_1$ xuất hiện ở cả 4 hàng, và theo bài A1, dùng ở nhiều nơi thì gradient phải cộng lại. Vậy cộng dọc theo trục đã được chép, ra vector 3 phần tử. Đó là đáp án câu dự đoán thứ hai.

```python
import numpy as np


def unbroadcast(grad, shape):
    """Cộng dọc theo các trục đã bị chép, để gradient về đúng shape của input."""
    while grad.ndim > len(shape):  # trục được thêm vào phía trước
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):  # trục cỡ 1 bị kéo ra
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


g = np.arange(12.0).reshape(4, 3)
print(unbroadcast(g, (3,)))
print(unbroadcast(g, (4, 1)).ravel())
print(unbroadcast(g, ()))
```

```text
[18. 22. 26.]
[ 3. 12. 21. 30.]
66.0
```

Có một cặp đối xứng đáng nhớ, và bài C5 sẽ gặp lại: **forward chép ra thì backward cộng lại, forward cộng lại thì backward chép ra**.

Quên bước này là lỗi thầm lặng: `b.grad` có shape $4\times3$, rồi `b = b - lr * b.grad` lại broadcast tiếp, và `b` biến thành ma trận $4\times3$ mà không có thông báo nào. (Viết `b -= ...` thì may hơn: numpy báo lỗi, vì không ghi được kết quả $4\times3$ vào mảng 3 phần tử.)

## 5. Bản đầy đủ: `mini.tape`

File `src/mini/tape.py` viết lại ý trên cho mảng, với cách tổ chức giống PyTorch hơn:

| Trong `Value` ở trên | Trong `mini.tape` và PyTorch | Vì sao đổi |
|---|---|---|
| `parents`, `send` nằm trên tensor | gom vào một nút riêng, `tensor.grad_fn` | xóa tensor đi thì đồ thị vẫn còn |
| `send` nhớ thẳng giá trị | nút giữ danh sách `saved` | giải phóng được sau backward, và phát hiện được khi giá trị đã bị sửa tại chỗ (bài B3) |
| xếp thứ tự trước | đếm số gradient còn thiếu | dùng được khi nhiều phần của đồ thị chạy song song |
| `send` viết bằng phép tính của numpy | viết bằng chính `Tensor` | lấy được đạo hàm bậc hai |

Dùng nó như dùng PyTorch. Đoạn dưới huấn luyện một mạng hai lớp học hàm $y=x^2$ và in loss của hai bên:

```python
import numpy as np
import torch

from mini import tape

rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 32)[:, None]
start = [rng.normal(size=(1, 16)), rng.normal(size=16), rng.normal(size=(16, 1)) * 0.1]


def train(make, relu):
    w1, b1, w2 = params = [make(p.copy()) for p in start]
    inputs, target, losses = make(x), make(x**2), []
    for step in range(301):
        loss = ((relu(inputs @ w1 + b1) @ w2 - target) ** 2.0).mean()
        loss.backward()
        for p in params:
            p.data -= 0.1 * p.grad.data
            p.grad = None
        if step % 100 == 0:
            losses.append(round(float(loss.data), 6))
    return losses


print("mini ", train(lambda v: tape.Tensor(v, requires_grad=True), tape.relu))
print("torch", train(lambda v: torch.tensor(v, requires_grad=True), torch.relu))
```

```text
mini  [0.142846, 0.002505, 0.00155, 0.001067]
torch [0.142846, 0.002505, 0.00155, 0.001067]
```

Cùng một con số tới chữ số thứ sáu. Nên mở file đó ra đọc: `Tensor`, `record`, `run_backward`, rồi tới các phép tính. Bài B2 và B3 sẽ dùng nó để giải thích từng hành vi của PyTorch.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Mỗi kết quả cần nhớ: từ ai sinh ra, và cách gửi gradient về. Phần còn lại là đi ngược theo thứ tự.
    2. Gradient phải cộng dồn (`+=`), vì một biến có thể được dùng ở nhiều nơi.
    3. Broadcasting là dùng lại nhiều lần, nên backward phải cộng dọc theo các trục đã chép.

## 6. Câu hỏi phỏng vấn

??? question "Viết autograd cho số trong 20 phút. Bắt đầu từ đâu?"
    Nói thiết kế trước khi gõ: lớp `Value` giữ `data`, `grad`, các input, và một hàm gửi gradient về. Viết `+` và `*` trước, rồi `backward` với topological sort, rồi thử ngay với $d=ab+a$ vì biểu thức này có biến dùng lại. Sau đó mới thêm `-`, `/`, `exp`, `tanh`. Cuối cùng kiểm tra bằng sai phân. Người chấm thường nhìn ba điểm: có `+=` không, có xếp thứ tự không, có tự nghĩ ra cách kiểm tra không.

??? question "Topological sort bằng đệ quy có vấn đề gì với mạng rất sâu?"
    Python giới hạn độ sâu đệ quy, mặc định 1000. Đồ thị dài vài nghìn nút, chẳng hạn RNN chạy nhiều bước, sẽ gây `RecursionError`. Cách sửa là thay đệ quy bằng một list các nút đang chờ do ta tự quản lý, hoặc đếm số gradient còn thiếu như `run_backward` trong `mini.tape`. Engine của PyTorch cũng không đệ quy theo đồ thị.

??? question "Kiểm tra gradient tự viết bằng cách nào?"
    So với sai phân hai phía $\frac{f(x+h)-f(x-h)}{2h}$, sai số cỡ $h^2$ thay vì $h$. Dùng float64 và $h$ khoảng $10^{-6}$: $h$ quá lớn thì công thức kém chính xác, quá nhỏ thì sai số làm tròn chiếm hết. PyTorch có sẵn `torch.autograd.gradcheck`, và nó cũng đòi input float64. Bài [A4](04-vjp-hay-gap.md) có ví dụ.

## 7. Bài tập

1. **(Cơ bản)** Thêm `tanh` và `exp` vào `Value`. Mỗi cái nên nhớ input hay output?

??? success "Lời giải"
    Nhớ output thì rẻ hơn, vì đạo hàm viết được theo output: $\tanh'=1-\tanh^2$ và $\exp'=\exp$. PyTorch cũng làm vậy.

    ```python
    import math


    def tanh(x):
        t = math.tanh(x.data)

        def send(grad):
            x.grad += grad * (1 - t * t)

        return Value(t, (x,), send)
    ```

2. **(Trung bình)** Viết `softmax` cho `Value`, chỉ dùng các phép đã có cộng thêm phép chia. Tính cross-entropy cho logits $(2,1,0)$ với nhãn 0, và kiểm tra gradient là $p-y$.

??? success "Lời giải"
    Cần thêm `log`, `exp` và lũy thừa (chia là nhân với lũy thừa $-1$). Softmax của $(2,1,0)$ là $(0.665,\,0.245,\,0.090)$, nên gradient theo logits là $(-0.335,\,0.245,\,0.090)$. Kata `kata_01_autograd_so` ở bài [E2](../e-phong-van/02-bai-code.md) có test cho phần này.

3. **(Khó)** Trong `mini.tape`, đổi `max(ready, key=...)` thành `ready[0]`. Gradient có đổi không? Vì sao PyTorch vẫn chọn nút tạo sau chạy trước?

??? success "Lời giải"
    Gradient không đổi (trừ sai số làm tròn do thứ tự cộng khác nhau): việc đợi đủ gradient đã được bảo đảm bằng bộ đếm, không phải bằng thứ tự ưu tiên. Ưu tiên nút tạo sau giúp đi ngược gần với thứ tự forward, nên giá trị trung gian được giải phóng sớm hơn. `AccumulateGrad` có ưu tiên cao nhất, nên chạy ngay khi gradient của tham số đã đủ. Nhờ vậy DDP (bài D4) gửi được gradient đi trong lúc backward vẫn đang chạy.
