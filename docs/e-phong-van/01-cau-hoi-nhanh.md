# E1. Câu hỏi nhanh

!!! abstract "Cách dùng trang này"
    Đọc câu hỏi, **nói to** câu trả lời trong 30 đến 60 giây, rồi mới mở ra so. Nói khác với nghĩ: nhiều chỗ tưởng hiểu, tới lúc nói mới thấy vấp.

    Đánh dấu câu nào vấp rồi quay lại bài được dẫn. Lần sau chỉ hỏi lại những câu đó.

    Câu trả lời ở đây ngắn, chỉ gồm ý phải có. Mỗi bài học còn có ba câu hỏi riêng ở cuối, không lặp lại ở đây.

## 1. Tensor và bộ nhớ

??? question "1. Tensor trong PyTorch gồm những gì?"
    Một storage (dải số một chiều) và thông tin cách đi trên đó: shape, stride, offset. Kèm kiểu số, thiết bị, và phần của autograd: `requires_grad`, `grad`, `grad_fn`. [B1](../b-torch/01-tensor.md)

??? question "2. Stride là gì? Cho tensor (2, 3, 4) liền mạch, stride bằng bao nhiêu?"
    Số ô phải nhảy để đi thêm một bước theo từng trục. Ở đây là (12, 4, 1). [B1](../b-torch/01-tensor.md)

??? question "3. Vì sao `x.T` gần như không tốn thời gian?"
    Chỉ đổi chỗ hai stride, không đụng tới dữ liệu. [B1](../b-torch/01-tensor.md)

??? question "4. Khi nào tensor không liền mạch? Có hại gì?"
    Sau `transpose`, `permute`, `expand`, cắt lát theo cột. `view` thường báo lỗi, và đọc theo hàng phải nhảy xa nên chậm hơn. `contiguous()` chép lại cho liền. [B1](../b-torch/01-tensor.md)

??? question "5. Quy tắc broadcasting?"
    So shape từ **phải** sang. Mỗi cặp trục phải bằng nhau, hoặc một bên bằng 1, hoặc không có. Trục cỡ 1 được kéo ra. Ví dụ `(3, 1)` với `(4,)` ra `(3, 4)`. [A3](../a-dao-ham/03-tu-viet-autograd.md)

??? question "6. `x[0]` và `x[[0]]` khác nhau thế nào?"
    `x[0]` là view, dùng chung bộ nhớ, bớt một trục. `x[[0]]` chọn theo danh sách nên chép dữ liệu, giữ nguyên số trục. [B1](../b-torch/01-tensor.md)

??? question "7. `memory_allocated` và `memory_reserved` khác nhau thế nào?"
    Cái đầu là phần các tensor đang sống chiếm. Cái sau là phần PyTorch đang giữ từ driver, gồm cả chỗ trống chờ dùng lại. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "8. float16 và bfloat16, chọn cái nào để huấn luyện?"
    bfloat16 nếu phần cứng hỗ trợ: khoảng giá trị như float32 nên không cần `GradScaler`. float16 chính xác hơn một chút, nhưng gradient nhỏ bị thành 0 và số trên 65504 thành vô cùng. [B5](../b-torch/05-vong-huan-luyen.md)

## 2. Autograd của PyTorch

??? question "9. `grad_fn` là gì?"
    Nút trong đồ thị backward ứng với phép đã sinh ra tensor. Nó giữ các giá trị cần để tính gradient, và nối tới các nút trước qua `next_functions`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "10. Leaf tensor là gì? Vì sao chỉ leaf có `.grad`?"
    Tensor không sinh ra từ phép tính được ghi lại, chẳng hạn tham số. Gradient của tensor trung gian bị bỏ để đỡ tốn bộ nhớ. Cần xem thì `retain_grad()`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "11. Engine chạy các nút theo thứ tự nào?"
    Đếm trước mỗi nút chờ gradient từ mấy nơi, đủ thì mới chạy. Trong các nút sẵn sàng, nút tạo sau chạy trước, riêng `AccumulateGrad` được ưu tiên nhất. [B2](../b-torch/02-do-thi-autograd.md)

??? question "12. `backward()` và `autograd.grad()` khác nhau thế nào?"
    `backward()` cộng vào `.grad` của các leaf. `grad()` trả gradient về cho input được chỉ định, không đụng tới `.grad`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "13. `retain_graph` và `create_graph` khác nhau thế nào?"
    `retain_graph` giữ lại giá trị đã lưu để backward lần nữa. `create_graph` ghi luôn cả phép tính gradient thành đồ thị, để lấy đạo hàm bậc hai. Bật cái sau thì mặc định bật cái trước. [B2](../b-torch/02-do-thi-autograd.md)

??? question "14. Vì sao gradient cộng dồn thay vì ghi đè?"
    Tham số dùng ở nhiều nơi phải gom gradient. Tiện thể cho phép gradient accumulation. Cái giá là phải `zero_grad()`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "15. Version counter dùng để làm gì?"
    Phát hiện giá trị đang được giữ cho backward bị sửa in-place. Nút ghi lại số phiên bản lúc giữ, so lại lúc dùng. [B3](../b-torch/03-in-place.md)

??? question "16. `y = x.relu(); y += 1` lỗi, mà `y = x * 2; y += 1` thì không. Vì sao?"
    ReLU giữ lại output `y`, phép nhân với hằng số thì không giữ `y`. [B3](../b-torch/03-in-place.md)

??? question "17. `no_grad` và `inference_mode`?"
    Cả hai không ghi đồ thị. `inference_mode` bỏ thêm version counter và theo dõi view nên nhanh hơn, đổi lại autograd không giữ được tensor sinh ra ở đó cho backward: `b * w` báo lỗi, `b + w` vẫn chạy. [B3](../b-torch/03-in-place.md)

??? question "18. `CopySlices` là gì?"
    Nút PyTorch đặt vào lịch sử của tensor gốc khi một view của nó bị sửa in-place. [B3](../b-torch/03-in-place.md)

??? question "19. Viết `autograd.Function` cần lưu ý gì?"
    Dùng `save_for_backward`, trả đúng một gradient cho mỗi input, `None` cho input không cần, và chạy `gradcheck` với float64. [B4](../b-torch/04-hook-custom.md)

??? question "20. Checkpointing đổi cái gì lấy cái gì?"
    Bỏ activation, tính lại khi backward. Bộ nhớ từ $n$ xuống cỡ $\sqrt n$, tốn thêm khoảng một forward. Phải khôi phục trạng thái ngẫu nhiên để Dropout ra đúng mask cũ. [B4](../b-torch/04-hook-custom.md)

??? question "21. Gradient của $C=AB$?"
    $\bar A=\bar CB^\top$, $\bar B=A^\top\bar C$. Quên thì dùng shape để tìm lại. [A4](../a-dao-ham/04-vjp-hay-gap.md)

??? question "22. Gradient của softmax với cross-entropy theo logits?"
    $p-y$. Nên gộp hai phép để tránh tràn số và $\ln0$. [A4](../a-dao-ham/04-vjp-hay-gap.md)

??? question "23. Straight-through estimator là gì?"
    Forward dùng hàm không có đạo hàm có ích (làm tròn, lấy dấu), backward cho gradient đi thẳng qua. Viết gọn: `x + (round(x) - x).detach()`. [B4](../b-torch/04-hook-custom.md)

## 3. Module, optimizer, huấn luyện

??? question "24. `parameter`, `buffer`, thuộc tính thường khác nhau thế nào?"
    Parameter: được học, có trong `state_dict`. Buffer: không học, có trong `state_dict`, theo mô hình sang GPU. Thuộc tính thường: không được cái nào. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "25. `model.eval()` làm gì?"
    Đặt `training=False` cho mọi module con. Dropout ngừng tắt ngẫu nhiên, BatchNorm dùng running mean. Không liên quan tới gradient. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "26. Adam và AdamW khác nhau thế nào?"
    Adam cộng weight decay vào gradient nên nó bị chuẩn hóa cùng gradient. AdamW trừ thẳng vào trọng số. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "27. Vì sao cần bias correction trong Adam?"
    $m$ và $v$ bắt đầu từ 0 nên những bước đầu bị nhỏ hơn thật. Chia cho $1-\beta^t$ để sửa. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "28. Clip gradient đặt ở đâu? Với `GradScaler` thì sao?"
    Sau `backward()`, trước `step()`. Có `GradScaler` thì phải `unscale_` trước khi clip. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "29. Mỗi tham số tốn bao nhiêu byte khi huấn luyện bằng Adam, float32?"
    16: trọng số 4, gradient 4, hai mảng của Adam 8. Chưa tính activation. [D3](../d-so-sanh/03-toc-do-bo-nho.md)

??? question "30. BatchNorm và LayerNorm khác nhau thế nào?"
    BatchNorm chuẩn hóa mỗi kênh qua các mẫu trong batch, có trạng thái, khác nhau giữa train và eval. LayerNorm chuẩn hóa trong từng mẫu, không phụ thuộc batch. Transformer dùng loại sau vì độ dài câu thay đổi và batch có thể nhỏ. [B5](../b-torch/05-vong-huan-luyen.md)

## 4. Bên dưới PyTorch

??? question "31. Dispatcher làm gì?"
    Tra bảng (phép, khóa) để chọn hàm C++. Khóa có ưu tiên: autocast, autograd, version counter và view, rồi mới tới CPU hoặc CUDA. Mỗi lớp làm việc của mình rồi gọi lớp kế. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "32. Vì sao đo thời gian trên GPU phải `synchronize`?"
    Gọi phép trên GPU chỉ là xếp việc vào hàng đợi rồi trả về ngay. Không đợi thì đo được thời gian xếp việc. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "33. Thiết bị `meta` để làm gì?"
    Tensor chỉ có shape và kiểu số, không có dữ liệu. Dùng dựng mô hình lớn mà không tốn bộ nhớ, hoặc suy ra shape. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "34. Kể các chặng của `torch.compile`."
    Dynamo lấy đồ thị từ bytecode, AOTAutograd tạo sẵn backward, tách nhỏ phép tính, Inductor gộp phép và sinh kernel. [B7](../b-torch/07-torch-compile.md)

??? question "35. Graph break là gì? Tìm bằng cách nào?"
    Chỗ Dynamo không gom tiếp được nên cắt đồ thị, để Python chạy đoạn đó. Tìm bằng `fullgraph=True` hoặc `TORCH_LOGS="graph_breaks"`. [B7](../b-torch/07-torch-compile.md)

??? question "36. Guard là gì?"
    Điều kiện kiểm tra trước mỗi lần gọi: kiểu số, shape, giá trị Python. Sai thì biên dịch lại. [B7](../b-torch/07-torch-compile.md)

??? question "37. Fusion giúp gì?"
    Gộp nhiều phép từng phần tử thành một kernel, đi qua mảng một lượt thay vì nhiều lượt. Giảm đọc ghi bộ nhớ. [B7](../b-torch/07-torch-compile.md)

## 5. JAX

??? question "38. Trace là gì?"
    Chạy hàm một lần với vật thế chỗ (tracer) chỉ có shape và kiểu số, ghi lại các phép tính thành jaxpr. [C2](../c-jax/02-trace-jaxpr.md)

??? question "39. Vì sao `if x > 0` lỗi trong `jit` mà `if x.shape[0] > 0` thì không?"
    Shape biết lúc trace, giá trị thì không. [C2](../c-jax/02-trace-jaxpr.md)

??? question "40. Khi nào `jit` biên dịch lại?"
    Khi shape, kiểu số, cấu trúc pytree, giá trị static, hoặc chính hàm được truyền vào thay đổi. Ít gặp hơn: số Python đổi thành mảng (`weak_type`), hoặc mảng được chia lên thiết bị theo cách khác. [C3](../c-jax/03-jit.md)

??? question "41. `static_argnums` dùng khi nào?"
    Khi cần giá trị lúc trace: trong `range`, `if`, làm shape. Chỉ nên dùng cho thứ ít thay đổi và hash được. [C3](../c-jax/03-jit.md)

??? question "42. `scan` hơn vòng `for` ở chỗ nào?"
    Vòng `for` bị trải ra nên jaxpr dài theo số bước, biên dịch lâu. `scan` là một phép duy nhất. [C3](../c-jax/03-jit.md)

??? question "43. Vì sao `while_loop` không lấy gradient ngược được?"
    Không biết trước số bước nên không biết cấp bao nhiêu bộ nhớ để giữ giá trị trung gian. [C3](../c-jax/03-jit.md)

??? question "44. `jax.grad` hoạt động thế nào?"
    Linearize: chạy JVP, tính ngay phần giá trị, ghi lại phần tuyến tính theo tangent. Rồi transpose chương trình tuyến tính đó để đi ngược. [C5](../c-jax/05-grad.md)

??? question "45. `vmap` có phải là vòng lặp không?"
    Không. Nó đổi từng phép thành bản cho cả batch theo batching rule. [C4](../c-jax/04-tu-viet-jax.md)

??? question "46. Vì sao JAX dùng key tường minh cho số ngẫu nhiên?"
    Trạng thái ẩn là side effect, không hợp với hàm thuần. Key tường minh còn giúp lặp lại kết quả và chạy song song. [C1](../c-jax/01-ham-thuan.md)

??? question "47. Pytree là gì?"
    Cấu trúc lồng nhau gồm dict, list, tuple với mảng ở tận cùng. Mọi phép biến đổi của JAX nhận và trả pytree. [C1](../c-jax/01-ham-thuan.md)

??? question "48. Leaked tracer là gì?"
    Giá trị trung gian lúc trace bị cất ra ngoài hàm rồi dùng sau đó. Sửa bằng cách trả nó về như một kết quả. [C2](../c-jax/02-trace-jaxpr.md)

??? question "49. `donate_argnums` làm gì?"
    Cho phép ghi kết quả đè lên bộ nhớ của input. Dùng cho tham số và trạng thái optimizer, để không phải giữ cả bản cũ lẫn bản mới. [C3](../c-jax/03-jit.md)

??? question "50. Tính gradient từng mẫu thế nào?"
    `jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))(params, xs, ys)`. [C6](../c-jax/06-ghep-bien-doi.md)

## 6. Nhiều GPU và tình huống

??? question "51. DDP hoạt động thế nào?"
    Mỗi GPU một tiến trình với bản mô hình riêng. Hook trên `AccumulateGrad` gom gradient theo nhóm và all-reduce ngay trong lúc backward. [D4](../d-so-sanh/04-nhieu-gpu.md)

??? question "52. FSDP khác DDP thế nào?"
    FSDP chia tham số, gradient và trạng thái optimizer cho các GPU, gom đủ tham số của từng lớp khi cần. Tốn trao đổi hơn, nhưng chứa được mô hình lớn hơn. [D4](../d-so-sanh/04-nhieu-gpu.md)

??? question "53. Loss là `nan`. Làm gì đầu tiên?"
    Xác định forward hay backward, từ bước đầu hay sau một lúc. Rồi `set_detect_anomaly` hoặc `jax_debug_nans` để tìm đúng phép. [D2](../d-so-sanh/02-tim-loi.md)

??? question "54. Bộ nhớ GPU tăng dần qua từng bước. Nghi gì?"
    Có tensor còn nối với đồ thị cũ. Tăng nhanh thì thường là gom output hoặc `loss` chưa qua backward, như vòng đánh giá quên `no_grad()`. Tăng rất chậm thì có thể là cộng dồn `loss` thay vì `loss.item()`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "55. Trước khi chạy huấn luyện dài thì thử gì?"
    Loss lúc đầu gần $\ln C$. Học thuộc một batch. Sửa một input và xem output nào đổi. [D2](../d-so-sanh/02-tim-loi.md)
