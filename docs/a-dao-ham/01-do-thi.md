# A1. Đồ thị tính toán và chain rule

!!! abstract "Học xong bài này"
    - Vẽ được đồ thị của một biểu thức và tính gradient trên đó bằng tay.
    - Giải thích được vì sao phải đi **ngược**, và vì sao mỗi nút chỉ nên chạy một lần.
    - Biết vì sao gradient ở chỗ rẽ nhánh phải **cộng lại**.

    **Cần biết trước:** [bài 0](../index.md), và đạo hàm của tích, tổng.

    **Cách đọc:** đọc hết trong một lần. Đây là bài nền cho mọi bài sau.

!!! predict "Dự đoán trước khi đọc"
    1. $y=x+x$, rồi lại lấy $y$ cộng với chính nó, lặp 30 lần. Từ $x$ tới kết quả có bao nhiêu đường đi khác nhau?
    2. Một tensor được dùng ở hai chỗ. Gradient của nó là tổng, trung bình, hay giá trị tính sau cùng?

## 1. Hai cách tìm gradient, một cách không dùng được

Vẫn là $d=a\times b+a$ với $a=2$, $b=3$. Cách thô nhất để biết $d$ đổi thế nào theo $a$: nhích $a$ lên một chút rồi tính lại. Cách này gọi là **sai phân**.

$$
a=2.001:\quad d=2.001\times3+2.001=8.004,\qquad\frac{8.004-8}{0.001}=4 .
$$

Cách này đúng, và không cần biết công thức đạo hàm nào. Vấn đề là mỗi lần tính lại chỉ cho gradient của **một** biến. Mạng có 7 tỉ tham số thì phải chạy mạng 7 tỉ lần cho một bước cập nhật.

Cần một cách tính được **mọi** gradient chỉ trong một lượt.

## 2. Chia phép tính thành các bước nhỏ

Viết lại phép tính, mỗi dòng chỉ có một phép:

$$
c=a\times b=6,\qquad d=c+a=8 .
$$

![Đồ thị của d = a·b + a, có giá trị ở chiều đi và gradient ở chiều về](../assets/a1-do-thi.svg)

*Số đen là giá trị, tính theo chiều mũi tên. Số cam là gradient của $d$ theo nút đó, tính ngược chiều mũi tên.*

Với từng phép nhỏ, đạo hàm quá dễ:

| Phép | Đạo hàm theo input thứ nhất | theo input thứ hai |
|---|---|---|
| $c=a\times b$ | $\partial c/\partial a=b=3$ | $\partial c/\partial b=a=2$ |
| $d=c+a$ | $\partial d/\partial c=1$ | $\partial d/\partial a=1$ |

Mỗi con số này gọi là **đạo hàm cục bộ**: nó chỉ cần biết input và output của đúng một phép, không cần biết phép đó nằm ở đâu trong mạng. Đây là lý do thư viện làm được việc này: chỉ cần viết sẵn đạo hàm cho vài trăm phép cơ bản, rồi ghép lại.

## 3. Ghép lại: nhân dọc đường, cộng các đường

Nhìn từ $a$ tới $d$. Có **hai đường**:

- Đường qua $c$: $a$ nhích 1 thì $c$ nhích 3, $c$ nhích 3 thì $d$ nhích 3. Đóng góp $3\times1=3$.
- Đường đi thẳng: $a$ nhích 1 thì $d$ nhích 1. Đóng góp $1$.

Khi $a$ nhích, cả hai ảnh hưởng xảy ra cùng lúc, nên $d$ nhích tổng cộng $3+1=4$. Đúng con số ở mục 1.

!!! theorem "Quy tắc trên đồ thị (chain rule)"
    Gradient của output theo một nút bằng tổng qua mọi đường đi từ nút đó tới output, mỗi đường đóng góp tích các đạo hàm cục bộ dọc đường:

    $$
    \frac{\partial d}{\partial a}=\sum_{P}\;\prod_{e\in P}g_e .
    $$

    $P$ là một đường đi từ $a$ tới $d$, $e$ là một cạnh (mũi tên) trên đường đó, $g_e$ là đạo hàm cục bộ của cạnh $e$. Ở ví dụ trên có hai đường: đường qua $c$ cho tích $3\times1$, đường đi thẳng cho $1$, cộng lại được $4$.

Câu dự đoán thứ hai vì vậy có đáp án là **tổng**. Không phải vì ai đó quy ước như thế, mà vì hai ảnh hưởng cùng xảy ra.

## 4. Vì sao không liệt kê từng đường

Quy tắc trên đúng nhưng chưa dùng ngay được, vì số đường có thể khổng lồ. Lấy $x_1=x+x$, $x_2=x_1+x_1$, cứ thế 30 lần. Ở mỗi bước có hai cạnh để chọn, nên có $2^{30}$ đường, hơn một tỉ. Mà mạng này chỉ có 30 phép cộng.

Mẹo: các đường dùng chung rất nhiều đoạn. Thay vì đi từng đường, ta đi từ output về, và tại mỗi nút **gom hết** những gì gửi tới nó rồi mới đi tiếp, đúng một lần.

```python
def gradient(edges, output):
    """edges: các cạnh (từ, tới, đạo hàm cục bộ), xếp theo thứ tự tính forward."""
    grad, visited = {output: 1.0}, 0
    for source, target, local in reversed(edges):
        grad[source] = grad.get(source, 0.0) + grad[target] * local
        visited += 1
    return grad, visited


edges = [("a", "c", 3.0), ("b", "c", 2.0), ("c", "d", 1.0), ("a", "d", 1.0)]
print(gradient(edges, "d")[0])

chain = [(i, i + 1, 1.0) for i in range(30) for _ in range(2)]  # x cộng với chính nó, 30 lần
grad, visited = gradient(chain, 30)
print("gradient", grad[0], "| số đường", 2**30, "| số cạnh đã đi", visited)
```

```text
{'d': 1.0, 'a': 4.0, 'c': 1.0, 'b': 2.0}
gradient 1073741824.0 | số đường 1073741824 | số cạnh đã đi 60
```

Phần chính là dòng `grad[source] = ...`: lấy gradient của `target` nhân với đạo hàm cục bộ trên cạnh, rồi cộng thêm vào phần `source` đã gom được.

Hơn một tỉ đường, nhưng chỉ đi qua 60 cạnh. Đây là **reverse-mode automatic differentiation**, còn gọi là backpropagation. Toàn bộ `loss.backward()` là vòng lặp ba dòng ở trên, cộng thêm phần quản lý.

Đáp số ở đây không phải là số gần đúng như cách nhích ở mục 1. Mỗi bước dùng công thức đạo hàm đúng, nên sai số chỉ là sai số làm tròn của máy.

## 5. Thứ tự đi: phải đợi đủ

Vòng lặp trên chỉ đúng nhờ một điều kiện: khi xử lý một nút, **mọi** gradient gửi tới nút đó đã có mặt. Nếu thiếu thì sao?

Lấy $x=2$, $a=3x=6$, $y=a\times a+a=42$. Gradient đúng là $\frac{dy}{da}=2a+1=13$, rồi $\frac{dy}{dx}=13\times3=39$.

Nút $a$ nhận gradient từ hai nơi: phép nhân gửi $12$, phép cộng gửi $1$. Giả sử chương trình thấy $12$ là vội tính tiếp cho $x$:

- Nếu sau đó **bỏ qua** số $1$ tới muộn: $x$ nhận $36$. Sai.
- Nếu **tính lại** khi số $1$ tới: $x$ nhận $36+3=39$. Đúng, nhưng nút $a$ phải chạy hai lần. Với nhiều chỗ rẽ nối tiếp nhau, ta quay lại cảnh $2^{30}$.

Cách đúng là đợi. Có hai kiểu làm:

- **Sắp xếp trước** (*topological order*): xếp các nút thành một hàng, sao cho nút nào cũng đứng sau mọi nơi dùng nó, rồi xử lý lần lượt. JAX có sẵn thứ tự này: jaxpr ghi các phép theo thứ tự tính, nên chỉ cần đọc từ dưới lên.
- **Đếm số gradient còn thiếu:** với mỗi nút, đếm trước có bao nhiêu nơi sẽ gửi gradient về. Mỗi lần nhận thì trừ một, về 0 thì nút đã đủ và được xử lý. PyTorch làm cách này.

## 6. Đồ thị được dựng lúc nào

Đồ thị có thể sinh ra theo hai cách:

- **Dựng trong lúc chạy** (*define-by-run*, đồ thị động). Mỗi phép tính vừa cho kết quả vừa ghi thêm một nút. Lần chạy sau dựng đồ thị mới. `if` và `for` của Python hoạt động bình thường, vì đồ thị chỉ ghi những gì **đã xảy ra**. PyTorch mặc định làm vậy.
- **Dựng trước rồi mới chạy** (đồ thị tĩnh). Có cả chương trình trong tay thì tối ưu được: gộp phép tính, bỏ phép thừa, sắp xếp bộ nhớ. Đổi lại, chương trình phải được biết trước khi có số. JAX với `jit` thuộc loại này.

Ngày nay ranh giới mờ đi: `torch.compile` lấy đồ thị tĩnh từ code PyTorch động, còn JAX không có `jit` thì chạy từng phép như PyTorch.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Mỗi phép chỉ cần biết đạo hàm cục bộ của nó. Ghép lại bằng cách nhân dọc đường và cộng các đường.
    2. Đi ngược từ output, gom đủ gradient ở mỗi nút rồi mới đi tiếp: mỗi cạnh chỉ đi một lần, dù số đường là khổng lồ.
    3. PyTorch ghi đồ thị trong lúc chạy. JAX lấy cả chương trình ra trước.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Autograd là tính đạo hàm bằng sai phân."** Sai phân cho kết quả gần đúng và cần một lần chạy cho mỗi biến. Autograd dùng công thức đúng của từng phép.
    - **"Autograd là đạo hàm ký hiệu như Wolfram Alpha."** Nó không tạo ra một biểu thức. Nó tính ra **con số** của đạo hàm tại điểm đang xét.
    - **"Đồ thị động chậm vì phải dựng lại mỗi lần."** Việc ghi thêm nút rất rẻ so với một phép nhân ma trận lớn. Điểm yếu đáng kể hơn là thư viện không thấy trước cả chương trình để tối ưu.

## 8. Câu hỏi phỏng vấn

??? question "Vì sao deep learning dùng reverse mode mà không phải forward mode?"
    Vì có rất nhiều tham số và chỉ một loss. Reverse mode cho gradient theo **mọi** input sau một lượt đi ngược, forward mode cho đạo hàm theo **một hướng** của input sau một lượt. Với hàng tỉ tham số thì reverse rẻ hơn hẳn. Cái giá là phải lưu giá trị trung gian của forward. Chi tiết ở bài [A2](02-forward-reverse.md).

??? question "Gradient có luôn tồn tại không? ReLU tại 0 thì sao?"
    Không. $\max(x,0)$ không có đạo hàm tại 0. Thư viện chọn một giá trị trong khoảng hợp lệ (*subgradient*), PyTorch và JAX đều chọn 0 cho ReLU. Hai thư viện không phải lúc nào cũng chọn giống nhau: tại $x=0$, đạo hàm của `abs` là 0 trong PyTorch và 1 trong JAX.

??? question "Vòng `for` và `if` trong forward ảnh hưởng gì tới backward của PyTorch?"
    Không cần xử lý gì thêm. Đồ thị chỉ ghi các phép tính thật sự đã chạy. Vòng lặp 5 lần thì đồ thị dài ra 5 lần, nhánh `if` không chạy thì không có trong đồ thị. Hệ quả cần nói thêm: tham số chỉ nằm ở nhánh không chạy sẽ có `.grad` là `None`, và điều này gây lỗi với DDP (cách huấn luyện trên nhiều GPU, bài [D4](../d-so-sanh/04-nhieu-gpu.md)) nếu không khai báo `find_unused_parameters`.

## 9. Bài tập

1. **(Cơ bản)** Cho $x=1$, $u=2x$, $v=u^2$, $y=uv$. Vẽ đồ thị, tính $dy/dx$ bằng tay theo hai cách: liệt kê đường, và đi ngược.

??? success "Lời giải"
    $u=2$, $v=4$, $y=8$. Đạo hàm cục bộ: $\partial u/\partial x=2$, $\partial v/\partial u=2u=4$, $\partial y/\partial u=v=4$, $\partial y/\partial v=u=2$. Hai đường: $x\to u\to y$ cho $2\times4=8$; $x\to u\to v\to y$ cho $2\times4\times2=16$. Tổng $24$. Đi ngược: $y$ gửi $4$ cho $u$ và $2$ cho $v$; $v$ gửi $2\times4=8$ cho $u$; $u$ có đủ $12$, gửi $12\times2=24$ cho $x$. Kiểm tra: $y=8x^3$, đạo hàm $24$.

2. **(Trung bình)** Sửa hàm `gradient` để nó cũng chạy đúng khi `edges` **không** được xếp theo thứ tự tính. Gợi ý: đếm số gradient còn thiếu.

??? success "Lời giải"
    Đếm số cạnh đi ra khỏi mỗi nút (mỗi cạnh như vậy sẽ mang về một gradient). Bắt đầu từ output. Mỗi khi xử lý một nút, gửi gradient cho các nút trước nó và trừ số đếm; nút nào về 0 thì cho vào hàng đợi.

    ```python
    from collections import defaultdict


    def gradient(edges, output):
        incoming, owed = defaultdict(list), defaultdict(int)
        for source, target, local in edges:
            incoming[target].append((source, local))
            owed[source] += 1
        grad, ready = defaultdict(float, {output: 1.0}), [output]
        while ready:
            node = ready.pop()
            for source, local in incoming[node]:
                grad[source] += grad[node] * local
                owed[source] -= 1
                if owed[source] == 0:
                    ready.append(source)
        return dict(grad)


    print(gradient([("a", "d", 1.0), ("c", "d", 1.0), ("b", "c", 2.0), ("a", "c", 3.0)], "d"))
    ```

    Cách này giả định mọi nút đều dẫn tới output. Nếu có nút không dẫn tới output thì phải đếm **chỉ trên phần đồ thị tới được từ output**, đúng như engine của PyTorch làm.
