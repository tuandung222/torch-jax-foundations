# E3. Phỏng vấn thử

!!! abstract "Cách dùng"
    Ba buổi, mỗi buổi khoảng 45 phút. Nhờ một người bạn đọc câu hỏi, hoặc tự ghi âm rồi nghe lại. Cũng có thể đưa câu trả lời cùng thang chấm bên dưới cho một trợ lý AI và nhờ chấm.

    Đừng mở bài học trong lúc làm. Câu nào không biết thì nói cách mình sẽ **tìm ra** câu trả lời, vì đó cũng là thứ được chấm.

## Thang chấm

Chấm mỗi câu từ 1 tới 4:

| Điểm | Câu trả lời |
|---:|---|
| 1 | Nêu được tên khái niệm, không giải thích được |
| 2 | Đúng ở mức sử dụng: biết dùng gì, khi nào |
| 3 | Giải thích được cơ chế, tự nêu được ví dụ nhỏ |
| 4 | Như trên, và nói được hệ quả thực tế, giới hạn, hoặc cách kiểm chứng |

Mức 3 ở phần lớn câu là đủ tốt cho đa số vị trí. Với vị trí thiên về hạ tầng huấn luyện thì cần nhiều câu mức 4.

## Buổi 1. Cơ chế của PyTorch

**Phần 1, 25 phút.** Một câu mở, rồi đào sâu dần. Dừng ở đâu là biết mình hiểu tới đâu.

1. Khi gọi `loss.backward()` thì chuyện gì xảy ra?
2. Đồ thị đó được tạo lúc nào, và chứa gì?
3. Nếu một tensor được dùng ở hai nơi thì engine xử lý thế nào?
4. Vì sao gọi `backward()` lần hai lại lỗi? Có trường hợp nào không lỗi không?
5. Sửa một tensor in-place thì khi nào hỏng? PyTorch biết bằng cách nào?
6. Viết ra công thức backward của phép nhân ma trận.

??? success "Ý phải có"
    1. Đi ngược từ `loss.grad_fn`, mỗi nút tính VJP, leaf cộng vào `.grad`.
    2. Tạo trong lúc forward. Mỗi nút là một phép backward, giữ giá trị cần thiết, nối tới nút trước.
    3. Đếm số nơi còn chờ, cộng dồn, chỉ chạy khi đủ. Điểm 4: nói được vì sao chạy sớm thì sai hoặc chậm theo cấp số nhân.
    4. Giá trị đã giữ bị xóa để trả bộ nhớ. Không lỗi khi không có gì được giữ, như phép cộng.
    5. Hỏng khi ghi đè lên giá trị đang được giữ. Version counter. Điểm 4: nêu được `.data` qua mặt cơ chế này.
    6. $\bar A=\bar CB^\top$, $\bar B=A^\top\bar C$, và kiểm tra bằng shape.

    Bài liên quan: [A4](../a-dao-ham/04-vjp-hay-gap.md), [B2](../b-torch/02-do-thi-autograd.md), [B3](../b-torch/03-in-place.md).

**Phần 2, 20 phút.** Bài code [01](02-bai-code.md#bai-01-autograd-cho-so): autograd cho số.

## Buổi 2. Viết code và tìm lỗi

**Phần 1, 20 phút.** Bài code [05](02-bai-code.md#bai-05-causal-self-attention): causal self-attention. Sau đó trả lời:

1. Làm sao biết mask đúng mà không cần đáp án?
2. Bộ nhớ của bản này tăng thế nào theo độ dài câu? Giảm bằng cách nào?
3. Khi sinh từng token thì sửa gì?

??? success "Ý phải có"
    1. Sửa token tương lai, xem output quá khứ có đổi không. Hoặc lấy gradient của output quá khứ theo input tương lai.
    2. Ma trận trọng số tăng theo $T^2$. Dùng `scaled_dot_product_attention`, checkpointing.
    3. KV cache, và mask khi cụm mới có nhiều token.

**Phần 2, 25 phút.** Tìm mọi lỗi trong đoạn sau. Có **sáu** lỗi.

```text
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(16, 16) for _ in range(3)]
        self.head = nn.Linear(16, 4)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x).relu()
        return self.head(x).softmax(dim=-1)

model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
total = 0
for x, y in train_loader:
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    total += loss

for x, y in valid_loader:
    pred = model(x).argmax(dim=0)
    correct += (pred == y).sum().item()
```

??? success "Sáu lỗi"
    1. `self.layers` là list thường: ba lớp đó không được huấn luyện, không được lưu. Dùng `nn.ModuleList`.
    2. Softmax trong mô hình cộng với softmax trong `cross_entropy`.
    3. Thiếu `optimizer.zero_grad()`: gradient cộng dồn qua mọi bước.
    4. `total += loss` giữ các nút đồ thị của mọi bước. Activation đã được trả sau `backward()`, nên rò rỉ chậm. Dùng `loss.item()` hoặc `loss.detach()`.
    5. Vòng đánh giá thiếu `no_grad()`. Thiếu `model.eval()` là thói quen xấu, dù mạng này chưa có Dropout hay BatchNorm.
    6. `argmax(dim=0)` lấy theo trục batch. Phải là `dim=-1`.

    Thêm một lỗi nhỏ: `correct` chưa được khởi tạo. Điểm 4 cho ai nói được lỗi nào làm chương trình **dừng** và lỗi nào **im lặng**. Làm dừng: `correct` chưa khởi tạo, và lỗi 6 khi batch size khác 4 (trừ batch size 1, vì khi đó broadcasting làm phép so sánh vẫn chạy). Với `dim=0`, `pred` luôn có 4 phần tử (số lớp), còn `y` có số phần tử bằng batch size, nên phép so sánh báo lỗi. Im lặng: lỗi 1 tới 5.

## Buổi 3. JAX và thiết kế

**Phần 1, 20 phút.**

1. `jax.jit` làm gì ở lần gọi đầu và các lần sau?
2. Đoạn này in gì, vì sao?

    ```python
    import jax


    @jax.jit
    def f(x):
        print("trace", x.shape)
        return x + 1


    f(jax.numpy.ones(2))
    f(jax.numpy.zeros(2))
    f(jax.numpy.ones(3))
    ```

3. `jax.grad` tạo ra gradient bằng cách nào? So với PyTorch.
4. Vì sao `vmap(grad(f))` chạy được mà không ai viết riêng cho tổ hợp đó?
5. Khi nào không nên chọn JAX?

??? success "Ý phải có"
    1. Trace ra jaxpr, chuyển sang StableHLO, XLA biên dịch, cất theo shape và kiểu số. Các lần sau tra cache.
    2. Hai dòng: `trace (2,)` và `trace (3,)`. Lần hai cùng shape nên không chạy thân hàm.
    3. Linearize rồi transpose. PyTorch có VJP viết sẵn cho từng phép và engine đi trên đồ thị lúc chạy.
    4. Mỗi phép biến đổi là một interpreter, chuyển việc cho tầng dưới. Kết quả của `grad` là hàm thường.
    5. Cần nhiều mô hình có sẵn, shape thay đổi liên tục, `if` và vòng lặp thay đổi theo dữ liệu, nhóm chưa quen.

    Bài liên quan: [C2](../c-jax/02-trace-jaxpr.md) tới [C6](../c-jax/06-ghep-bien-doi.md).

**Phần 2, 25 phút.** Tình huống: *"Huấn luyện mô hình ngôn ngữ 3 tỉ tham số trên một máy 8 GPU, mỗi GPU 40 GB. Hiện tại báo hết bộ nhớ. Trình bày cách làm."*

Tự nói trong 10 phút trước khi mở phần dưới.

??? success "Dàn ý của một câu trả lời tốt"
    1. **Hỏi lại:** hết bộ nhớ ở bước đầu hay sau một lúc? Batch, độ dài câu, kiểu số, optimizer đang dùng?
    2. **Nhẩm:** 3 tỉ × 16 byte = 48 GB với Adam và float32. Đã vượt 40 GB trước khi tính activation, nên giảm batch hay checkpointing **không đủ**.
    3. **Phương án:** FSDP chia cho 8 GPU còn khoảng 6 GB mỗi GPU cho tham số, gradient và trạng thái. Dùng thêm bfloat16 cho activation. Còn thiếu thì checkpointing từng khối.
    4. **Kiểm chứng:** chạy với mô hình nhỏ trước, so loss vài bước giữa một GPU và FSDP. Đo bộ nhớ cao nhất, số token mỗi giây.
    5. **Rủi ro:** lưu checkpoint khi tham số nằm rải trên nhiều GPU, clip gradient phải tính chuẩn qua tất cả, `torch.compile` có thể phải biên dịch lại khi độ dài câu thay đổi.

    Bước 2 quan trọng nhất: nhẩm xem phần nào đang chiếm chỗ rồi mới chọn cách. Ở đây phép nhẩm cho thấy chỉ bật checkpointing thì không đủ.

    Bài liên quan: [D3](../d-so-sanh/03-toc-do-bo-nho.md), [D4](../d-so-sanh/04-nhieu-gpu.md).

## Trước ngày phỏng vấn

- Xem lại "Nếu chỉ nhớ ba điều" của mọi bài, khoảng 30 phút.
- Viết lại bài code 01 và 05 không nhìn gì.
- Chuẩn bị hai câu chuyện thật của mình: một lần tìm lỗi khó, một lần làm chương trình nhanh hơn hoặc nhẹ hơn. Nói theo thứ tự: triệu chứng, giả thuyết, cách kiểm tra, kết quả.
- Khi không biết, nói thẳng rồi suy luận từ cái đã biết: "Phần này mình chưa đọc mã nguồn, nhưng từ việc nó phải giữ input cho backward, mình đoán là...". Câu như vậy được điểm. Đoán bừa thì mất điểm.
