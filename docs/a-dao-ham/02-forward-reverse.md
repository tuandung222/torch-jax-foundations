# A2. Forward mode, reverse mode: JVP và VJP

!!! abstract "Học xong bài này"
    - Hiểu JVP và VJP là gì, và vì sao không thư viện nào tính cả ma trận Jacobian.
    - Đếm được chi phí của forward mode và reverse mode, rồi chọn đúng cách.
    - Biết vì sao huấn luyện tốn bộ nhớ hơn suy luận.

    **Cần biết trước:** bài [A1](01-do-thi.md), và phép nhân ma trận.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai, cần cho bài C6.

!!! predict "Dự đoán trước khi đọc"
    1. Hàm có 1000 input và 1 output. Tính đủ gradient thì reverse mode cần mấy lượt? Forward mode cần mấy lượt?
    2. Ba ma trận $1000\times1000$ nhân với nhau rồi nhân với một vector. Nên nhân từ bên nào trước?

## 1. Khi input và output đều là vector

Ở bài A1, mọi thứ là số. Trong mạng thật, một lớp nhận vector và trả vector, nên đạo hàm của nó là cả một bảng.

Lấy hàm hai input, hai output:

$$
f(x,y)=(x\,y,\;\;x+y),\qquad\text{tại }x=2,\;y=3 .
$$

Bảng đạo hàm, gọi là **Jacobian**, có mỗi hàng là một output và mỗi cột là một input:

$$
J=\begin{pmatrix}\partial(xy)/\partial x&\partial(xy)/\partial y\\ \partial(x+y)/\partial x&\partial(x+y)/\partial y\end{pmatrix}=\begin{pmatrix}3&2\\1&1\end{pmatrix}.
$$

Bảng này dùng để trả lời hai câu hỏi:

- **"Nếu input nhích theo hướng $v$ thì output nhích thế nào?"** Lấy $J v$. Với $v=(1,0)$, tức chỉ $x$ nhích: $Jv=(3,1)$, đúng **cột** thứ nhất.
- **"Biết gradient của loss theo các output là $u$, gradient của loss theo các input là bao nhiêu?"** Lấy $u^\top J$. Với $u=(1,0)$, tức loss chỉ phụ thuộc output đầu: $u^\top J=(3,2)$, đúng **hàng** thứ nhất.

Câu thứ nhất là **JVP** (*Jacobian-vector product*), câu thứ hai là **VJP** (*vector-Jacobian product*). Backward của một lớp chính là một VJP: nhận gradient theo output, trả gradient theo input.

```python
import jax
import torch

print("jax jvp", jax.jvp(lambda x, y: (x * y, x + y), (2.0, 3.0), (1.0, 0.0))[1])
_, pull = jax.vjp(lambda x, y: (x * y, x + y), 2.0, 3.0)
print("jax vjp", pull((1.0, 0.0)))

x = torch.tensor([2.0, 3.0], requires_grad=True)
out = torch.stack([x[0] * x[1], x[0] + x[1]])
out.backward(gradient=torch.tensor([1.0, 0.0]))  # đưa u vào, nhận u^T J
print("torch vjp", x.grad)
```

```text
jax jvp (Array(3., dtype=float32, weak_type=True), Array(1., dtype=float32, weak_type=True))
jax vjp (Array(3., dtype=float32, weak_type=True), Array(2., dtype=float32, weak_type=True))
torch vjp tensor([3., 2.])
```

Chữ `weak_type=True` trong kết quả của JAX thì bỏ qua được. Chú ý dòng PyTorch: `backward(gradient=u)` chính là VJP. Khi loss là một số, $u$ là $1$ và PyTorch tự điền giúp. Khi output là vector mà không đưa $u$ thì PyTorch báo lỗi, vì nó không biết loss phụ thuộc vào từng output thế nào.

## 2. Vì sao không ai tính cả Jacobian

Một lớp có 4096 input và 4096 output thì Jacobian có gần 17 triệu số. Với cả batch và nhiều lớp, không thể lưu nổi.

Điều may mắn là **không cần**. Với phép nhân từng phần tử $z=x\odot w$, Jacobian là ma trận đường chéo, gần như toàn số 0. VJP của nó chỉ là $u\odot w$: một phép nhân từng phần tử, không có ma trận nào. Mỗi phép cơ bản đều có công thức JVP và VJP gọn như vậy, và thư viện chỉ lưu các công thức đó.

## 3. Nhân từ bên nào

Mạng ba lớp có Jacobian là tích ba ma trận:

$$
J=J_3\,J_2\,J_1 .
$$

Giả sử mỗi ma trận cỡ $1000\times1000$. Sau lớp cuối là loss, và loss là một số. Vì vậy gradient của loss theo output của mạng là một vector hàng $u^\top$ có 1000 phần tử, đứng ở đầu trái của tích. Có hai cách nhân:

| Thứ tự | Phép tính | Số phép nhân |
|---|---|---:|
| Từ phải sang | $u^\top\big(J_3(J_2J_1)\big)$ | $1000^3+1000^3+1000^2\approx2\times10^9$ |
| Từ trái sang | $\big((u^\top J_3)J_2\big)J_1$ | $3\times1000^2=3\times10^6$ |

Chênh nhau hơn 600 lần, chỉ do đặt dấu ngoặc. Bắt đầu từ phía có vector thì mọi bước đều là vector nhân ma trận, không bước nào phải nhân hai ma trận lớn. Đó cũng là đáp án câu dự đoán thứ hai: với $J_3J_2J_1v$ thì vector ở bên phải, nên nhân $J_1v$ trước.

- Khi có một loss và nhiều tham số, vector nằm ở phía **output**. Ta nhân từ output về, mỗi bước là một VJP. Đó là **reverse mode**.
- Khi có một input và nhiều output, vector nằm ở phía **input**. Ta nhân từ input tới, mỗi bước là một JVP. Đó là **forward mode**.

## 4. Đếm số lượt

Muốn cả bảng $J$ của hàm có $n$ input và $m$ output:

- Mỗi JVP cho một **cột**, nên forward mode cần $n$ lượt.
- Mỗi VJP cho một **hàng**, nên reverse mode cần $m$ lượt.

| Tình huống | $n$ | $m$ | Nên dùng |
|---|---:|---:|---|
| Huấn luyện mạng | hàng tỉ | 1 | reverse, 1 lượt |
| Đạo hàm theo thời gian của một mô phỏng | 1 | nhiều | forward, 1 lượt |
| Jacobian vuông, nhỏ | 10 | 10 | thường forward, vì không phải lưu gì |

Đáp án câu dự đoán đầu: reverse cần **1** lượt, forward cần **1000**.

Một lượt tốn bao nhiêu? VJP của mỗi phép tốn cỡ bằng chính phép đó, nhiều nhất là vài lần. Với $C=AB$, forward là một phép nhân ma trận, backward là hai. Vậy cả lượt đi ngược tốn khoảng vài lần forward, **bất kể có bao nhiêu tham số**. Đây là điều làm cho deep learning khả thi.

## 5. Cái giá của reverse mode: bộ nhớ

Đạo hàm cục bộ của $a\times b$ cần giá trị của $a$ và $b$. Forward mode tính đạo hàm **cùng lúc** với giá trị, nên dùng xong là bỏ. Reverse mode phải đi tới tận loss rồi mới quay lại, nên mọi giá trị cần cho đường về phải được **giữ** suốt thời gian đó.

Mạng 100 lớp thì phải giữ activation của 100 lớp. Khi suy luận, chỉ cần giữ lớp hiện tại. Đó là lý do:

- `torch.no_grad()` giảm bộ nhớ khi suy luận: không ghi đồ thị thì không phải giữ gì.
- Gradient checkpointing (bài [B4](../b-torch/04-hook-custom.md)) bỏ bớt activation rồi tính lại khi cần, đổi thời gian lấy bộ nhớ.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. JVP: biết input nhích thế nào, tính output nhích thế nào. VJP: biết gradient theo output, tính gradient theo input. Thư viện chỉ tính hai thứ này, không tính cả Jacobian.
    2. Một loss và nhiều tham số thì dùng reverse mode: một lượt cho mọi gradient, tốn khoảng vài lần forward.
    3. Reverse mode phải giữ giá trị trung gian. Với batch lớn, phần lớn bộ nhớ huấn luyện nằm ở đó.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [A3](03-tu-viet-autograd.md).

---

## 6. Ghép hai mode: tích Hessian với vector

*Dùng ở bài C6, và khi được hỏi về tối ưu bậc hai.*

Hessian là bảng đạo hàm bậc hai. Với $n$ tham số nó có $n^2$ số, không lưu nổi. Nhưng nhiều giải thuật chỉ cần $Hv$, tức gradient đổi thế nào khi tham số nhích theo hướng $v$.

Đây đúng là câu hỏi của JVP, chỉ khác là hàm được hỏi là hàm tính gradient. Vậy ta chạy forward mode **trên** hàm gradient, còn bản thân hàm gradient dùng reverse mode. Chi phí chỉ khoảng vài lần tính một gradient.

Thử với $f(x,y)=x^2y$ tại $(2,3)$. Gradient là $(2xy,\;x^2)=(12,4)$, Hessian là $\begin{pmatrix}6&4\\4&0\end{pmatrix}$. Với $v=(1,0)$, $Hv=(6,4)$.

```python
import jax
import jax.numpy as jnp

f = lambda p: p[0] ** 2 * p[1]
p, v = jnp.array([2.0, 3.0]), jnp.array([1.0, 0.0])
print(jax.jvp(jax.grad(f), (p,), (v,)))  # (gradient, Hv)
```

```text
(Array([12.,  4.], dtype=float32), Array([6., 4.], dtype=float32))
```

Trong PyTorch, cách tương đương là `torch.func.jvp(torch.func.grad(f), (p,), (v,))`, hoặc gọi `autograd.grad` hai lần với `create_graph=True`.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Backward tính Jacobian của từng lớp rồi nhân lại."** Không có Jacobian nào được tạo ra. Mỗi phép nhận gradient của output và trả thẳng gradient của input.
    - **"Forward mode là forward pass."** Forward pass là tính giá trị. Forward mode là một cách lấy đạo hàm, đi cùng chiều với forward pass.
    - **"Reverse mode lúc nào cũng tốt hơn."** Chỉ khi output ít hơn input nhiều. Forward mode không cần lưu activation.

## 8. Câu hỏi phỏng vấn

??? question "Cần cả Jacobian của một hàm 100 input, 100 output. Làm thế nào cho nhanh?"
    Chạy một JVP (hoặc VJP) cho từng vector đơn vị, nhưng đừng lặp bằng `for`: dùng `vmap` để chạy cả 100 cái như một batch. `jax.jacfwd` là `vmap` của JVP, `jax.jacrev` là `vmap` của VJP; PyTorch có `torch.func.jacfwd` và `jacrev`. Với bảng vuông, `jacfwd` thường nhẹ hơn vì không phải lưu giá trị trung gian. Với Hessian, cách thường dùng là `jacfwd(jacrev(f))`.

??? question "Backward đắt hơn forward bao nhiêu lần? Vì sao?"
    Khoảng 2 lần là con số hay gặp với mạng toàn phép nhân ma trận. Forward có một phép $C=AB$, backward có hai: một cho gradient của $A$, một cho gradient của $B$ (công thức ở bài [A4](04-vjp-hay-gap.md)). Lớp đầu tiên thường không cần gradient theo dữ liệu nên bớt được một. Con số thực tế còn phụ thuộc bộ nhớ và cách cài đặt từng phép.

??? question "`loss.backward()` trên một tensor không phải số thì báo lỗi gì, và sửa thế nào?"
    Báo *grad can be implicitly created only for scalar outputs*. Reverse mode cần một vector $u$ ở phía output để bắt đầu. Có hai cách: rút về một số bằng `loss.mean()` hoặc `loss.sum()`, hoặc đưa thẳng `u` qua `backward(gradient=u)`. Gọi `loss.sum().backward()` tương đương với $u$ toàn số 1.

## 9. Bài tập

1. **(Cơ bản)** $f(x)=(\sin x,\;x^2)$ tại $x=0$. Viết Jacobian. Cần mấy JVP, mấy VJP để có đủ nó?

??? success "Lời giải"
    $J=\begin{pmatrix}\cos0\\2\cdot0\end{pmatrix}=\begin{pmatrix}1\\0\end{pmatrix}$. Một JVP là đủ (một input), hoặc hai VJP (hai output).

2. **(Trung bình)** Viết forward mode bằng **dual number**: một lớp giữ cặp (giá trị, đạo hàm), định nghĩa phép cộng và nhân. Dùng nó tính đạo hàm của $a\times b+a$ theo $a$ tại $(2,3)$.

??? success "Lời giải"
    ```python
    class Dual:
        def __init__(self, value, dot):
            self.value, self.dot = value, dot

        def __add__(self, other):
            return Dual(self.value + other.value, self.dot + other.dot)

        def __mul__(self, other):
            return Dual(self.value * other.value, self.dot * other.value + self.value * other.dot)


    a, b = Dual(2.0, 1.0), Dual(3.0, 0.0)  # a nhích, b đứng yên
    d = a * b + a
    print(d.value, d.dot)  # 8.0 4.0
    ```

    Không có đồ thị nào được lưu. `mini.trace` dùng đúng ý này cho `jvp` (bài C4).

3. **(Khó)** Một lớp $y=Wx$ với $W$ cỡ $m\times n$. Viết VJP theo $x$ và theo $W$ mà không viết ra Jacobian. Jacobian theo $W$ có bao nhiêu phần tử?

??? success "Lời giải"
    Gradient theo $x$ là $W^\top u$ (cỡ $n$), theo $W$ là $u\,x^\top$ (cỡ $m\times n$). Jacobian của $y$ theo $W$ có $m\times(mn)$ phần tử. Với $m=n=4096$ là khoảng $6.9\times10^{10}$ số, trong khi $u\,x^\top$ chỉ cần $1.7\times10^7$.
