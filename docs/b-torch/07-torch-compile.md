# B7. `torch.compile`

!!! abstract "Học xong bài này"
    - Kể được bốn chặng của `torch.compile` và việc của mỗi chặng.
    - Đoán được code nào gây graph break, code nào gây biên dịch lại, và cách sửa.
    - So sánh được với `jax.jit`.

    **Cần biết trước:** bài [B2](02-do-thi-autograd.md), [B6](06-duong-di-cua-mot-op.md) mục 1 và 2.

    **Cách đọc:** mục 1 đến 4 là phần chính. Mục 5 và 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Hàm có dòng `if y.sum() > 0:`. `torch.compile` báo lỗi, chạy sai, hay vẫn chạy đúng?
    2. Lần đầu gọi hàm đã compile thì chậm. Đổi batch size từ 3 sang 4, rồi sang 5. Mỗi lần có biên dịch lại không?

## 1. Vì sao cần

**Biên dịch** (*compile*) là dịch cả một đoạn chương trình thành lệnh máy trước khi chạy, thay vì để Python làm từng dòng. Chương trình làm việc đó gọi là *trình biên dịch*. Dịch tốn thời gian một lần, các lần sau chạy nhanh. Nó gần giống việc database đọc cả câu SQL, lập kế hoạch rồi mới chạy.

Chạy từng phép một (*eager mode*) có hai chỗ phí:

- Mỗi phép đi qua dispatcher một lần (bài B6).
- Mỗi phép đọc dữ liệu từ bộ nhớ rồi ghi lại. Tính `(x * 2 + 1).relu()` là ba lượt đi qua cả mảng.

Nếu biết trước cả ba phép, có thể sinh ra **một** kernel đi qua mảng một lượt, làm cả ba việc trên từng phần tử. Việc này gọi là **fusion**. Muốn làm được, phải có đồ thị của cả đoạn chương trình trước khi chạy.

## 2. Bốn chặng

![Bốn chặng của torch.compile, từ code Python tới kernel](../assets/b7-compile.svg)

**Chặng 1. TorchDynamo: lấy đồ thị ra từ code Python.** Trước khi chạy một hàm, Python dịch mã nguồn thành một danh sách lệnh nhỏ gọi là *bytecode*. Dynamo chen vào đúng lúc hàm sắp chạy, và tự đọc từng lệnh trong danh sách đó. Lúc đọc, nó dùng *tensor giả*: tensor chỉ có shape và kiểu số, không có số nào bên trong. Như vậy là đủ để biết mỗi phép cho ra shape gì mà không phải tính thật. Các phép tính tensor gặp trên đường được gom thành một **đồ thị FX**, là kiểu dữ liệu PyTorch dùng để lưu một danh sách phép tính.

Gặp thứ không hiểu được thì Dynamo **ngắt đồ thị** ở đó (*graph break*), để Python chạy đoạn ấy, rồi gom tiếp.

**Chặng 2. AOTAutograd: tạo sẵn đồ thị backward.** Nó chạy thử cả forward lẫn backward với tensor giả, được một đồ thị chung, rồi cắt làm hai nửa: forward và backward. Giá trị nào nửa forward tính ra mà nửa backward cần tới thì phải được giữ lại. Vì vậy cắt ở đâu sẽ quyết định giữ những gì (mục 5 có ví dụ).

**Chặng 3. Tách nhỏ phép tính** (*decomposition*). Hàng nghìn phép của PyTorch được viết lại theo một tập nhỏ hơn nhiều, để chặng sau đỡ phải lo từng phép. Thật ra việc này diễn ra ngay trong lúc AOTAutograd chạy thử, trước khi cắt đồ thị. Tách thành một chặng riêng chỉ để dễ hiểu.

**Chặng 4. TorchInductor: sinh code.** Nó gộp phép tính lại rồi viết ra kernel: bằng Triton cho GPU (một ngôn ngữ giống Python để viết code chạy trên GPU), bằng C++ cho CPU.

Xem thử đồ thị mà Dynamo lấy được. Tham số `backend` của `torch.compile` là một hàm: nó nhận đồ thị từ Dynamo và trả về thứ sẽ được chạy. Mặc định, phần này là các chặng 2 đến 4. Ở đây ta thay bằng hàm `show` tự viết. Hàm này cất đồ thị (`graph_module`) vào một list rồi trả lại y nguyên, nên không có tối ưu nào xảy ra:

```python
import torch

graphs = []


def show(graph_module, example_inputs):  # một "backend" chỉ ghi lại đồ thị rồi chạy nguyên
    graphs.append(graph_module)
    return graph_module.forward


@torch.compile(backend=show)
def f(x):
    y = x * 2
    return (y + 1).relu()


f(torch.ones(3))
print(graphs[0].code.strip())
```

```text
def forward(self, L_x_ : torch.Tensor):
    l_x_ = L_x_
    y = l_x_ * 2;  l_x_ = None
    add = y + 1;  y = None
    relu = add.relu();  add = None
    return (relu,)
```

Đồ thị được in ra dưới dạng một hàm Python, với đúng ba phép: `* 2`, `+ 1`, `relu`. `L_x_` là tên Dynamo đặt cho input `x`. Các đoạn như `y = None` chỉ để trả bộ nhớ sớm, đọc lướt qua được.

## 3. Graph break

Đổi hàm trên, thêm một câu `if` phụ thuộc vào **giá trị** của tensor:

```python
import torch

graphs = []


def show(graph_module, example_inputs):
    graphs.append(graph_module.code.strip())
    return graph_module.forward


@torch.compile(backend=show)
def f(x):
    y = x * 2
    if y.sum() > 0:
        y = y + 1
    return y * 3


print(f(torch.ones(2)), "số đồ thị:", len(graphs))
print(graphs[0], "\n---\n" + graphs[1])
print(f(-torch.ones(2)), "số đồ thị:", len(graphs))
```

```text
tensor([9., 9.]) số đồ thị: 2
def forward(self, L_x_ : torch.Tensor):
    l_x_ = L_x_
    y = l_x_ * 2;  l_x_ = None
    sum_1 = y.sum()
    gt = sum_1 > 0;  sum_1 = None
    return (gt, y)
---
def forward(self, L_y_ : torch.Tensor):
    l_y_ = L_y_
    y = l_y_ + 1;  l_y_ = None
    mul = y * 3;  y = None
    return (mul,)
tensor([-6., -6.]) số đồ thị: 3
```

Đáp án câu dự đoán đầu: **vẫn chạy đúng**. Dynamo chỉ có tensor giả, không có giá trị của `y.sum()`, nên không biết đi nhánh nào. Nó cắt tại đó. Đồ thị thứ nhất tính tới `gt`, tức kết quả của phép so sánh `y.sum() > 0`. Python thật xem `gt` rồi chọn nhánh. Đồ thị thứ hai tính phần còn lại của nhánh đó, gồm `+ 1` và `* 3`. Khi gọi với số âm, nhánh không có `+ 1` chưa từng được biên dịch, nên có thêm đồ thị thứ ba.

Giá phải trả: hai kernel không gộp được với nhau, và CPU phải đợi GPU để biết giá trị của `gt`.

Những thứ hay gây graph break: `if` và `while` trên giá trị tensor, `.item()`, `print(tensor)`, gọi thư viện C mà Dynamo không hiểu. Cách sửa thường gặp:

| Thay | Bằng |
|---|---|
| `if cond: y = a` `else: y = b` | `y = torch.where(cond, a, b)` |
| nhánh nặng, chỉ muốn chạy một | `torch.cond(pred, f, g, (x,))` |
| `print`, ghi log trong forward | đưa ra ngoài hàm |

Để tìm: `torch.compile(f, fullgraph=True)` **báo lỗi** ngay khi có graph break. Còn biến môi trường `TORCH_LOGS="graph_breaks"` in ra từng chỗ.

## 4. Guard và biên dịch lại

Đồ thị được lấy ra dựa trên các giả định: input có kiểu số này, shape này, `self.training` là `True`. Dynamo ghi các giả định đó thành **guard**, là những phép kiểm tra nhanh chạy trước mỗi lần gọi. Đúng hết thì dùng lại bản đã biên dịch. Có cái sai thì biên dịch bản mới và cất thêm.

```python
import torch

graphs = []


def show(graph_module, example_inputs):
    graphs.append(graph_module)
    return graph_module.forward


@torch.compile(backend=show)
def f(x, scale):
    return x.sum() * scale


for shape, scale in [((3,), 2.0), ((3,), 2.0), ((4,), 2.0), ((5,), 2.0), ((6,), 2.0)]:
    f(torch.ones(shape), scale)
    print(shape, "tổng số lần biên dịch:", len(graphs))
f(torch.ones(3, 3), 2.0)
print("đổi số chiều:", len(graphs))
f(torch.ones(3).double(), 2.0)
print("đổi kiểu số:", len(graphs))
```

```text
(3,) tổng số lần biên dịch: 1
(3,) tổng số lần biên dịch: 1
(4,) tổng số lần biên dịch: 2
(5,) tổng số lần biên dịch: 2
(6,) tổng số lần biên dịch: 2
đổi số chiều: 3
đổi kiểu số: 4
```

Đáp án câu dự đoán thứ hai: sang 4 thì **có**, sang 5 thì **không**. Lần đầu, Dynamo giả định cỡ là hằng số 3. Khi thấy cỡ thay đổi, nó biên dịch lại một bản coi cỡ đó là **biến** (*dynamic shape*), dùng được cho mọi cỡ từ 2 trở lên. Cỡ 0 và 1 được biên dịch riêng, vì cỡ 1 còn liên quan tới broadcasting và cỡ 0 là tensor rỗng. Đổi số chiều hay kiểu số thì vẫn cần bản mới.

Biên dịch lại quá nhiều lần (mặc định 8 lần cho một chỗ) thì Dynamo bỏ cuộc và chạy eager. Xem lý do bằng `TORCH_LOGS="recompiles"`. Biết trước cỡ nào sẽ thay đổi thì khai báo bằng `torch.compile(dynamic=True)` hoặc `mark_dynamic`.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Dynamo lấy đồ thị từ bytecode, AOTAutograd tạo sẵn backward, Inductor gộp phép và sinh kernel.
    2. Gặp thứ không hiểu thì ngắt đồ thị, kết quả vẫn đúng nhưng mất tốc độ. `fullgraph=True` để phát hiện.
    3. Guard là các giả định được kiểm tra mỗi lần gọi. Giả định sai thì biên dịch lại.

**Lần đọc đầu có thể dừng ở đây**, rồi sang bài [C1](../c-jax/01-ham-thuan.md).

---

## 5. Hai đồ thị của AOTAutograd

*Nối bài này với phần A và bài C5.*

Lấy $f(x)=\sum\sin(e^x)$. Hàm `aot_function` chạy riêng chặng AOTAutograd. Nó nhận hai hàm do `show` tạo ra, một cho đồ thị forward, một cho đồ thị backward, và mỗi hàm in đồ thị của mình. `make_boxed_func` chỉ đổi cách truyền tham số, không cần để ý:

```python
import torch
from functorch.compile import aot_function, make_boxed_func


def show(name):
    def compiler(graph_module, example_inputs):
        print(f"[{name}]", graph_module.code.strip(), sep="\n")
        return make_boxed_func(graph_module.forward)

    return compiler


f = aot_function(lambda x: x.exp().sin().sum(), show("forward"), show("backward"))
f(torch.ones(3, requires_grad=True)).backward()
```

```text
[forward]
def forward(self, primals_1):
    exp = torch.ops.aten.exp.default(primals_1);  primals_1 = None
    detach = torch.ops.aten.detach.default(exp)
    sin = torch.ops.aten.sin.default(exp)
    sum_1 = torch.ops.aten.sum.default(sin);  sin = None
    return (sum_1, exp, detach)
[backward]
def forward(self, exp, detach, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [3]);  tangents_1 = None
    cos = torch.ops.aten.cos.default(exp);  exp = None
    mul = torch.ops.aten.mul.Tensor(expand, cos);  expand = cos = None
    detach_1 = torch.ops.aten.detach.default(detach);  detach = None
    mul_1 = torch.ops.aten.mul.Tensor(mul, detach_1);  mul = detach_1 = None
    return (mul_1,)
```

`primals_1` là input. `tangents_1` là gradient của output, tức $\bar y$ ở bài A4.

Đọc dòng `return` của forward: ngoài kết quả `sum_1`, nó trả thêm `exp` và `detach`. Đó là các giá trị được giữ lại, và chúng hiện ra thành **input** của backward. Backward cần $e^x$ ở hai chỗ: để tính $\cos(e^x)$ cho phép `sin`, và để làm đạo hàm của chính phép `exp`. Còn `detach` chỉ là `exp` sau khi gọi `detach()`, dùng chung bộ nhớ, nên thật ra chỉ phải giữ một mảng.

Trong autograd thường, giá trị được giữ nằm khuất trong các nút C++. Ở đây nó là một phần của đồ thị, nên trình biên dịch cân nhắc được: giữ `exp`, hay giữ `x` rồi tính lại? Đây là bài toán gradient checkpointing (bài [B4](04-hook-custom.md)). Nó được giải tự động bằng thuật toán *min-cut*: tìm chỗ cắt giữa hai đồ thị sao cho lượng dữ liệu phải giữ là ít nhất.

Vì có cả hai đồ thị ngay từ đầu nên gọi là *ahead-of-time*: backward được biên dịch trước khi có ai gọi `backward()`.

## 6. So với `jax.jit` và `torch.export`

| | `torch.compile` | `torch.export` | `jax.jit` |
|---|---|---|---|
| Lấy đồ thị bằng | đọc bytecode | đọc bytecode hoặc chạy thử với tensor giả | chạy thử hàm với vật thế chỗ |
| Gặp `if` trên giá trị | ngắt đồ thị, vẫn chạy | báo lỗi | báo lỗi |
| Shape đổi | biên dịch lại, rồi chuyển sang shape động | phải khai báo trước | biên dịch lại cho **mỗi** shape |
| Side effect trong hàm | giữ đúng như Python | chỉ xảy ra lúc export, có khi kèm cảnh báo | chỉ xảy ra lúc chạy thử |
| Dùng để | tăng tốc code có sẵn | mang mô hình ra khỏi Python | cách viết mặc định của JAX |

(*Side effect* là việc hàm làm ngoài chuyện trả kết quả: in ra màn hình, sửa biến bên ngoài, ghi file.)

Sự khác nhau nằm ở mục tiêu. `torch.compile` phải chạy đúng với code PyTorch **bất kỳ** đã viết từ trước, nên nó chấp nhận đồ thị bị cắt vụn. JAX đòi hỏi người viết theo khuôn, đổi lại luôn có đồ thị trọn vẹn.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Thêm `torch.compile` là chắc chắn nhanh hơn."** Mô hình toàn phép nhân ma trận lớn thì eager đã gần tối ưu. Lợi nhiều nhất khi có nhiều phép nhỏ gộp được.
    - **"Đo thấy chậm hơn nên compile vô dụng."** Lần gọi đầu có cả thời gian biên dịch. Phải chạy vài bước rồi mới đo.
    - **"Graph break làm sai kết quả."** Không. Nó chỉ làm chậm.

## 8. Câu hỏi phỏng vấn

??? question "`torch.compile` khác `torch.jit.script` và `torch.jit.trace` thế nào?"
    `trace` chạy thử một lần và ghi lại phép tính, nên `if` bị đóng cứng theo nhánh của lần đó, cho kết quả **sai** với input khác mà chỉ in một `TracerWarning` lúc trace. `script` dịch mã nguồn, nhưng chỉ hiểu một phần nhỏ của Python nên hay phải viết lại code. Dynamo đọc bytecode, có guard để không sai, và có graph break để không bắt viết lại. Cả hai thuộc TorchScript, nay đã lỗi thời: ở bản 2.16, `torch.jit.script` và `torch.jit.trace` không còn trong API công khai. Thay vào đó dùng `torch.compile` để tăng tốc và `torch.export` để mang mô hình đi nơi khác.

??? question "Mô hình compile xong chạy chậm dần theo thời gian. Đoán nguyên nhân."
    Nghĩ tới biên dịch lại: có thứ gì đó đổi sau mỗi bước và làm guard sai, như shape, kiểu số, hay một giá trị Python. Bật `TORCH_LOGS="recompiles"` để xem đúng guard nào sai. Tùy kết quả mà padding về vài mức cố định, khai báo `dynamic=True`, hoặc truyền giá trị đó vào dưới dạng tensor. Nếu không thấy biên dịch lại thì nghĩ tới rò rỉ đồ thị (bài B2).

??? question "Đặt `torch.compile` trước hay sau DDP?"
    DDP là cách huấn luyện nhiều GPU ở bài [D4](../d-so-sanh/04-nhieu-gpu.md). Tài liệu PyTorch khuyên bọc DDP trước rồi mới compile: `torch.compile(DDP(model))`. PyTorch có phần `DDPOptimizer` cố ý cắt đồ thị theo các nhóm gradient, để việc gửi gradient vẫn xen được với backward. Nên kiểm tra tài liệu của đúng phiên bản đang dùng.

## 9. Bài tập

1. **(Cơ bản)** Viết lại hàm `f` ở mục 3 để chỉ còn một đồ thị.

??? success "Lời giải"
    ```python
    import torch


    @torch.compile(backend="eager", fullgraph=True)
    def f(x):
        y = x * 2
        return torch.where(y.sum() > 0, y + 1, y) * 3


    print(f(torch.ones(2)), f(-torch.ones(2)))  # [9, 9] và [-6, -6]
    ```

    Cả hai nhánh đều được tính. Với nhánh rẻ như ở đây thì tốt hơn nhiều so với ngắt đồ thị.

2. **(Trung bình)** Dùng `torch._dynamo.explain(f)(x)` cho hàm ở mục 3. Đọc `graph_count`, `graph_break_count`, `break_reasons`.

??? success "Lời giải"
    Hai đồ thị, một chỗ ngắt. Lý do nói tới việc rẽ nhánh theo giá trị tensor (`generic_jump`).

3. **(Khó)** Trong mục 4, đổi `scale` từ `2.0` sang `3.0` thì có biên dịch lại không? Dự đoán, thử, rồi giải thích. Nếu truyền `torch.tensor(3.0)` thì sao?

??? success "Lời giải"
    Có, một lần. Lần đầu, số `2.0` được coi là hằng số và bị guard theo giá trị. Thấy `3.0` thì guard sai, và Dynamo biên dịch một bản coi `scale` là biến, giống cách nó xử lý shape. Từ `4.0` trở đi không phải biên dịch nữa. Truyền tensor thì nó là input của đồ thị ngay từ đầu. Các giá trị Python khác như chuỗi hay `True`/`False` thì luôn bị guard theo giá trị, tương tự `static_argnums` của JAX (bài C3).
