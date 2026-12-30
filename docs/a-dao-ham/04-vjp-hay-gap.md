# A4. Gradient của các phép hay bị hỏi

!!! abstract "Học xong bài này"
    - Suy ra được gradient của phép nhân ma trận, softmax và cross-entropy, trong vài dòng.
    - Dùng shape để tự kiểm tra công thức mà không cần nhớ.
    - Biết mỗi phép cần giữ lại gì cho backward.

    **Cần biết trước:** bài [A2](02-forward-reverse.md) mục 1 và 2, bài [A3](03-tu-viet-autograd.md) mục 4.

    **Cách đọc:** nên lấy giấy bút làm lại từng phép. Mục 1 đến 4 là phần chính, mục 5 là bảng tra.

!!! predict "Dự đoán trước khi đọc"
    1. $C=AB$ với $A$ cỡ $2\times3$, $B$ cỡ $3\times4$. Gradient của loss theo $C$ cỡ $2\times4$. Chỉ dựa vào shape, gradient theo $A$ phải là tích của hai ma trận nào?
    2. Mô hình đã đoán đúng với xác suất $0.99$. Gradient của cross-entropy theo logit đúng lớn hay nhỏ?

Quy ước: $\bar C$ là gradient của loss theo $C$, luôn có cùng shape với $C$. Mỗi phép nhận $\bar C$ và phải trả về gradient cho từng input.

## 1. Phép nhân ma trận

Bắt đầu với cỡ nhỏ nhất: $A=(a_1\;\;a_2)$ và $B=\begin{pmatrix}b_1\\b_2\end{pmatrix}$. Khi đó $C=a_1b_1+a_2b_2$ là một số, và

$$
\bar a_1=\bar C\,b_1,\qquad\bar a_2=\bar C\,b_2 .
$$

Xếp lại thành hàng thì $\bar A=\bar C\,(b_1\;\;b_2)=\bar C\,B^\top$. Tương tự $\bar B=A^\top\bar C$.

Với ma trận lớn, mỗi phần tử của $C$ cũng là một tổng các tích như trên. Một phần tử của $A$ góp vào cả một hàng của $C$, nên gradient của nó là tổng các phần nhận về từ hàng đó. Viết tổng này cho mọi phần tử của $A$ thì được đúng một phép nhân ma trận:

$$
C=AB\quad\Longrightarrow\quad\bar A=\bar C\,B^\top,\qquad\bar B=A^\top\bar C .
$$

**Kiểm tra bằng shape.** Với cỡ ở câu dự đoán đầu: $\bar C$ là $2\times4$, $B^\top$ là $4\times3$, tích là $2\times3$, đúng cỡ của $A$. Thử ghép kiểu khác, như $B^\top\bar C$, thì không nhân được. Thường chỉ có một cách ghép vừa shape, nên đây là mẹo tốt khi lỡ quên công thức.

Chú ý $\bar A$ cần $B$, còn $\bar B$ cần $A$. Vậy lớp tuyến tính `x @ W` phải giữ lại **input** `x` để tính gradient cho `W`. Đây là phần lớn bộ nhớ activation của Transformer.

## 2. Tổng, trung bình, chuyển vị

- $s=\sum_ix_i$: mỗi $x_i$ góp vào $s$ với hệ số 1. Backward chép $\bar s$ ra mọi vị trí.
- $m=\frac1n\sum_ix_i$: như trên rồi chia cho $n$. Vì vậy với loss lấy trung bình, tăng batch size **không** làm gradient lớn lên theo. Với loss lấy tổng thì có.
- $Y=X^\top$: backward chuyển vị lại. Tương tự với `reshape`, `permute`: chỉ sắp xếp lại, không cần giữ gì ngoài shape.
- $y=x[i]$ (lấy phần tử): backward tạo mảng toàn 0 rồi đặt gradient vào đúng vị trí $i$. Nếu $i$ lặp lại, như khi tra embedding cho cùng một token hai lần, thì **cộng** vào.

Dòng cuối đáng nhớ: gradient của bảng embedding chỉ khác 0 ở các hàng có token xuất hiện trong batch.

## 3. Softmax với cross-entropy

Logits $z=(2,1,0)$, nhãn đúng là lớp đầu. Softmax cho $p=(0.665,\,0.245,\,0.090)$, và loss là $-\ln0.665=0.408$.

Viết loss theo $z$, dùng $\ln p_1=z_1-\ln\sum_je^{z_j}$:

$$
L=-z_1+\ln\sum_je^{z_j} .
$$

Lấy đạo hàm từng số hạng. Số hạng đầu cho $-1$ ở lớp đúng và $0$ ở lớp khác. Số hạng sau cho $\frac{e^{z_i}}{\sum_je^{z_j}}=p_i$. Cộng lại:

$$
\bar z=p-y,\qquad y=(1,0,0)\;\Rightarrow\;\bar z=(-0.335,\;0.245,\;0.090) .
$$

Bước cập nhật đi **ngược** dấu gradient. Vậy logit của lớp đúng (gradient âm) được đẩy lên, các logit khác (gradient dương) bị đẩy xuống. Lớp nào có xác suất càng xa nhãn thì bị đẩy càng mạnh. Khi mô hình đã đoán đúng với xác suất $0.99$, gradient chỉ còn $-0.01$, nên câu dự đoán thứ hai có đáp án là **nhỏ**.

**Vì sao phải gộp hai phép làm một?** Nếu tính softmax rồi mới lấy log, có hai chỗ hỏng:

- *Tràn số.* $e^{100}$ vượt quá float32 và thành `inf`. Cách sửa là trừ $\max z$ khỏi mọi logit trước khi lấy mũ. Softmax không đổi, vì tử và mẫu cùng được chia cho một số. Mẹo này gọi là **log-sum-exp**.
- *Log của 0.* Xác suất rất nhỏ bị làm tròn về 0, log thành $-\infty$, gradient thành `nan`.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([200.0, 0.0, -200.0], requires_grad=True)
target = torch.tensor(1)
naive = -torch.log(z.exp() / z.exp().sum())[target]
stable = F.cross_entropy(z, target)  # nhận logits, không nhận xác suất
print("tính rời:", naive.item(), "| gộp:", stable.item())
print("gradient:", torch.autograd.grad(stable, z)[0])
```

```text
tính rời: inf | gộp: 200.0
gradient: tensor([ 1., -1.,  0.])
```

Bản tính rời hỏng vì $e^{200}$ thành `inf`: xác suất của lớp đúng là $1/\infty=0$, và $-\ln0$ là `inf`. Bản gộp cho đúng 200, tức khoảng cách từ logit lớn nhất (200) tới logit của lớp đúng (0).

`F.cross_entropy` nhận **logits**. Đưa xác suất đã qua softmax vào là lỗi hay gặp: nó lấy softmax lần nữa, chương trình vẫn chạy, loss vẫn giảm, chỉ là học chậm và kém.

## 4. Kiểm tra bằng sai phân

Suy ra công thức xong thì nên kiểm tra lại, bằng cách so với sai phân hai phía (nhích lên và nhích xuống một lượng $h$):

```python
import numpy as np

rng = np.random.default_rng(0)
A, B, G = rng.normal(size=(2, 3)), rng.normal(size=(3, 4)), rng.normal(size=(2, 4))


def loss(A):  # G đóng vai gradient của loss theo C
    return (G * (A @ B)).sum()


numeric, h = np.zeros_like(A), 1e-6
for i in np.ndindex(A.shape):
    step = np.zeros_like(A)
    step[i] = h
    numeric[i] = (loss(A + step) - loss(A - step)) / (2 * h)
print("sai lệch dưới 1e-8:", np.abs(numeric - G @ B.T).max() < 1e-8)
```

```text
sai lệch dưới 1e-8: True
```

Chú ý mẹo trong hàm `loss`: nhân kết quả với một $G$ ngẫu nhiên rồi lấy tổng. Nhờ vậy gradient theo $C$ đúng bằng $G$, và ta thử được VJP với một $\bar C$ bất kỳ. Nếu chỉ lấy tổng thì $\bar C$ toàn số 1, và nhiều công thức sai vẫn qua được.

PyTorch làm sẵn việc này: `torch.autograd.gradcheck(f, inputs)`, với input kiểu float64.

## 5. Bảng tra

$\bar y$ là gradient của output. Dấu $\odot$ là nhân từng phần tử.

| Phép | Gradient cho input | Phải giữ lại |
|---|---|---|
| $y=a+b$ | $\bar y$ cho cả hai | không gì cả |
| $y=a\odot b$ | $\bar y\odot b$ và $\bar y\odot a$ | cả hai input |
| $C=AB$ | $\bar CB^\top$ và $A^\top\bar C$ | cả hai input |
| $y=e^x$ | $\bar y\odot y$ | output |
| $y=\tanh x$ | $\bar y\odot(1-y^2)$ | output |
| $y=\max(x,0)$ | $\bar y$ ở chỗ $y>0$, còn lại 0 | output |
| $y=\ln x$ | $\bar y/x$ | input |
| $y=\sum x$ | chép $\bar y$ ra | chỉ shape |
| broadcast | cộng dọc trục đã chép | chỉ shape |
| $y=x[\text{idx}]$ | cộng $\bar y$ vào vị trí `idx` | `idx` và shape |
| $y=\max_ix_i$ | $\bar y$ ở vị trí lớn nhất (bằng nhau thì `x.max()` chia đều, `x.max(dim)` chọn một) | vị trí đó |
| softmax rồi cross-entropy | $p-y$ | $p$ |

Các công thức này nằm trong file `tools/autograd/derivatives.yaml` của PyTorch. Đây là vài dòng trong đó (bản 2.16, rút gọn):

```yaml
- name: exp(Tensor self) -> Tensor
  self: grad * result.conj()

- name: sqrt(Tensor self) -> Tensor
  self: grad / (2 * result.conj())
```

`self` là input, `result` là output, `grad` là $\bar y$. `.conj()` là liên hợp phức, với số thực thì bỏ qua. PyTorch đọc file này rồi **sinh ra** code C++ cho từng nút `ExpBackward0`, `SqrtBackward0`. Phép nào nhắc tới `self` thì nút giữ input, nhắc tới `result` thì giữ output.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. $C=AB$ thì $\bar A=\bar CB^\top$, $\bar B=A^\top\bar C$. Quên thì dùng shape để tìm lại.
    2. Softmax với cross-entropy cho gradient $p-y$. Luôn đưa logits vào hàm loss, đừng tự lấy softmax trước.
    3. Mỗi phép giữ lại input, output, hoặc không gì cả. Điều đó quyết định bộ nhớ, và quyết định sửa in-place có an toàn không.

## 6. Câu hỏi phỏng vấn

??? question "Suy ra gradient của linear layer $Y=XW+b$ với batch."
    $\bar W=X^\top\bar Y$, $\bar X=\bar YW^\top$, $\bar b=$ tổng $\bar Y$ theo trục batch (vì $b$ được broadcast). Kiểm tra shape: $X$ là $B\times n$, $W$ là $n\times m$, $\bar Y$ là $B\times m$, nên $X^\top\bar Y$ là $n\times m$. Để ý $X^\top\bar Y$ là **tổng** các tích ngoài (outer product) của từng mẫu trong batch, nên gradient theo từng mẫu đã mất ở bước này. Muốn có gradient từng mẫu thì dùng `vmap` hoặc hook (bài [C6](../c-jax/06-ghep-bien-doi.md)).

??? question "Vì sao `sqrt` hay làm gradient thành `inf` hoặc `nan`?"
    Đạo hàm là $\frac{1}{2\sqrt x}$, tại 0 là `inf`. Nếu gradient đi tới là 0 thì $0\times\infty$ là `nan`, và `nan` lan ra mọi tham số. Hay gặp khi **tự viết** chuẩn của một vector bằng `(x**2).sum().sqrt()` và vector đó toàn số 0. `x.norm()` và `x.std()` của PyTorch đã xử lý trường hợp này (gradient bằng 0), còn `jnp.linalg.norm` và `jnp.std` của JAX thì vẫn cho `nan`. Cách sửa: `sqrt(x + eps)`, hoặc `clamp` trước khi lấy căn.

??? question "Đã dùng `torch.where` để tránh chia cho 0 mà vẫn `nan`, vì sao?"
    Vì **cả hai nhánh** đều được tính và đều có gradient. Nhánh không được chọn nhận gradient 0, nhưng $0\times\infty$ hoặc $0\times$`nan` vẫn là `nan`. Vì vậy `where` ở ngoài là chưa đủ, phải làm cho input của nhánh đó an toàn trước. Tự thử sửa rồi so với tình huống 6 ở bài [D2](../d-so-sanh/02-tim-loi.md). JAX bị y hệt với `jnp.where`.

## 7. Bài tập

1. **(Cơ bản)** Loss là $\frac1B\sum_i(\hat y_i-y_i)^2$. Viết $\bar{\hat y}$. Nhân đôi batch bằng cách lặp lại dữ liệu thì gradient theo tham số có đổi không?

??? success "Lời giải"
    $\bar{\hat y}_i=\frac2B(\hat y_i-y_i)$. Lặp lại dữ liệu thì mỗi mẫu xuất hiện hai lần nhưng hệ số còn một nửa, nên gradient theo tham số không đổi. Nếu dùng tổng thay cho trung bình thì gradient gấp đôi.

2. **(Trung bình)** $y=x/\lVert x\rVert$ (chuẩn hóa vector). Suy ra VJP. Gradient $\bar x$ có gì đặc biệt so với $x$?

??? success "Lời giải"
    $\bar x=\frac{1}{\lVert x\rVert}\big(\bar y-(\bar y\cdot y)\,y\big)$: lấy $\bar y$, bỏ đi phần song song với $y$. Vì vậy $\bar x$ luôn vuông góc với $x$. Hợp lý, vì kéo dài $x$ không làm $y$ đổi. Ta gặp lại điều này ở LayerNorm và cosine similarity.

3. **(Khó)** Suy ra VJP của attention $\text{out}=\operatorname{softmax}(QK^\top/\sqrt d)\,V$ theo $V$ và theo $S=QK^\top/\sqrt d$.

??? success "Lời giải"
    Đặt $P=\operatorname{softmax}(S)$ theo từng hàng, $O=PV$. Theo mục 1: $\bar V=P^\top\bar O$, $\bar P=\bar OV^\top$. Qua softmax, với mỗi hàng: $\bar s=p\odot(\bar p-(\bar p\cdot p))$, tức lấy $\bar p$ trừ đi trung bình có trọng số $p$, rồi nhân với $p$. Cuối cùng $\bar Q=\bar SK/\sqrt d$ và $\bar K=\bar S^\top Q/\sqrt d$. Backward phải giữ $P$, cỡ $T\times T$ cho mỗi head. FlashAttention tránh giữ cả $P$ bằng cách tính lại từng khối khi đi ngược.
