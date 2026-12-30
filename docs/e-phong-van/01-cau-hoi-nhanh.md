# E1. Câu hỏi nhanh

!!! abstract "Cách dùng trang này"
    Đọc câu hỏi, **nói to** câu trả lời trong 30 đến 60 giây, rồi mới mở ra so. Nói khác với nghĩ: nhiều chỗ tưởng hiểu, tới lúc nói mới thấy vấp.

    Đánh dấu câu nào vấp rồi quay lại bài được dẫn. Lần sau chỉ hỏi lại những câu đó.

    Câu trả lời ở đây viết như lời nói, chỉ gồm những ý phải có. Mỗi bài học còn có ba câu hỏi riêng ở cuối, không lặp lại ở đây.

## 1. Tensor và bộ nhớ

??? question "1. Tensor trong PyTorch gồm những gì?"
    Tensor gồm một storage, tức dải số nằm liền trong bộ nhớ, và thông tin cho biết đọc dải số đó thế nào: shape, stride, offset. Ngoài ra còn có kiểu số, thiết bị, và phần của autograd: `requires_grad`, `grad`, `grad_fn`. [B1](../b-torch/01-tensor.md)

??? question "2. Stride là gì? Cho tensor (2, 3, 4) liền mạch, stride bằng bao nhiêu?"
    Với mỗi trục, stride là số ô phải nhảy trong bộ nhớ để đi thêm một bước theo trục đó. Tensor (2, 3, 4) có stride (12, 4, 1): sang cột kế nhảy 1 ô, xuống hàng kế nhảy 4 ô, sang khối kế nhảy $3\times4=12$ ô. [B1](../b-torch/01-tensor.md)

??? question "3. Vì sao `x.T` gần như không tốn thời gian?"
    Vì nó chỉ đổi chỗ hai shape và hai stride. Dữ liệu trong bộ nhớ giữ nguyên, không có gì bị chép. [B1](../b-torch/01-tensor.md)

??? question "4. Khi nào tensor không liền mạch? Có hại gì?"
    Sau `transpose`, `permute`, `expand`, hoặc khi cắt lát theo cột. Lúc đó hai phần tử cạnh nhau theo trục cuối không còn nằm cạnh nhau trong bộ nhớ. Hậu quả là `view` thường báo lỗi, và đọc theo hàng phải nhảy xa nên chậm hơn. Gọi `contiguous()` thì PyTorch chép lại dữ liệu cho liền. [B1](../b-torch/01-tensor.md)

??? question "5. Quy tắc broadcasting?"
    So hai shape từ phải sang trái. Mỗi cặp trục phải bằng nhau, hoặc một bên bằng 1, hoặc một bên không có trục đó. Trục bằng 1 hoặc thiếu thì được lặp lại cho đủ. Ví dụ `(3, 1)` cộng với `(4,)` ra `(3, 4)`. [A3](../a-dao-ham/03-tu-viet-autograd.md)

??? question "6. `x[0]` và `x[[0]]` khác nhau thế nào?"
    `x[0]` lấy hàng đầu và bỏ luôn trục đó. Kết quả là view, dùng chung bộ nhớ với `x`. `x[[0]]` chọn hàng theo một danh sách, nên phải chép dữ liệu ra tensor mới, và vẫn giữ số trục. [B1](../b-torch/01-tensor.md)

??? question "7. `memory_allocated` và `memory_reserved` khác nhau thế nào?"
    `memory_allocated` là phần bộ nhớ mà các tensor đang tồn tại chiếm. `memory_reserved` là toàn bộ phần PyTorch đã xin từ driver, gồm cả chỗ trống giữ lại để dùng lần sau. Vì vậy con số sau luôn lớn hơn hoặc bằng con số đầu. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "8. float16 và bfloat16, chọn cái nào để huấn luyện?"
    Chọn bfloat16 nếu GPU hỗ trợ. Nó có khoảng giá trị rộng như float32, nên gradient nhỏ không bị thành 0 và không cần `GradScaler`. float16 chính xác hơn một chút, nhưng số trên 65504 thành vô cùng và gradient quá nhỏ thành 0. [B5](../b-torch/05-vong-huan-luyen.md)

## 2. Autograd của PyTorch

??? question "9. `grad_fn` là gì?"
    Là nút trong đồ thị backward, ứng với phép tính đã sinh ra tensor. Nút giữ các giá trị cần để tính gradient, và nối tới các nút trước nó qua `next_functions`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "10. Leaf tensor là gì? Vì sao chỉ leaf có `.grad`?"
    Là tensor không sinh ra từ một phép tính được autograd ghi lại, chẳng hạn tham số. Người dùng thường chỉ cần gradient của tham số, nên gradient của tensor trung gian dùng xong thì bỏ để đỡ tốn bộ nhớ. Muốn xem thì gọi `retain_grad()` trước khi backward. [B2](../b-torch/02-do-thi-autograd.md)

??? question "11. Engine chạy các nút theo thứ tự nào?"
    Engine đếm trước mỗi nút phải nhận gradient từ mấy nơi, và chỉ chạy nút khi đã nhận đủ. Nếu có nhiều nút cùng sẵn sàng thì nút tạo sau chạy trước. Riêng `AccumulateGrad` được ưu tiên nhất. [B2](../b-torch/02-do-thi-autograd.md)

??? question "12. `backward()` và `autograd.grad()` khác nhau thế nào?"
    `backward()` cộng gradient vào `.grad` của các leaf. `autograd.grad()` trả gradient về như kết quả của một hàm, cho đúng những input được chỉ định, và không đụng tới `.grad`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "13. `retain_graph` và `create_graph` khác nhau thế nào?"
    `retain_graph=True` giữ lại các giá trị đã lưu, để gọi backward thêm lần nữa trên cùng đồ thị. `create_graph=True` ghi cả phép tính gradient thành đồ thị, để lấy được đạo hàm bậc hai. Bật `create_graph` thì `retain_graph` mặc định cũng được bật. [B2](../b-torch/02-do-thi-autograd.md)

??? question "14. Vì sao gradient cộng dồn thay vì ghi đè?"
    Vì một tham số có thể được dùng ở nhiều nơi, và gradient của nó là tổng các phần từ mọi nơi đó. Cách làm này cũng cho phép chia batch lớn thành nhiều phần rồi cộng dồn gradient. Đổi lại, ta phải tự gọi `zero_grad()` giữa hai bước. [B2](../b-torch/02-do-thi-autograd.md)

??? question "15. Version counter dùng để làm gì?"
    Để phát hiện một giá trị đang chờ dùng cho backward mà đã bị sửa in-place. Mỗi lần tensor bị sửa, số phiên bản tăng 1. Nút ghi lại số phiên bản lúc giữ tensor, tới lúc backward thì so lại. Khác nhau thì báo lỗi, thay vì âm thầm cho gradient sai. [B3](../b-torch/03-in-place.md)

??? question "16. `y = x.relu(); y += 1` lỗi, mà `y = x * 2; y += 1` thì không. Vì sao?"
    Backward của ReLU cần output, nên nút đã giữ `y`. Sửa `y` thì giá trị đang giữ bị sai và PyTorch báo lỗi. Backward của phép nhân với hằng số chỉ cần hằng số đó, không giữ `y`, nên sửa thoải mái. [B3](../b-torch/03-in-place.md)

??? question "17. `no_grad` và `inference_mode`?"
    Cả hai đều không ghi đồ thị. `inference_mode` bỏ thêm version counter và việc theo dõi view, nên nhanh hơn. Đổi lại, tensor `b` tạo trong đó không được giữ lại cho backward: sau này `b * w` báo lỗi vì phép nhân cần giữ `b`, còn `b + w` vẫn chạy. [B3](../b-torch/03-in-place.md)

??? question "18. `CopySlices` là gì?"
    Là một loại `grad_fn`. Khi sửa in-place một view, chẳng hạn `base[0].mul_(10)`, thì `base` cũng đổi theo, nên PyTorch phải sửa lại đồ thị của `base`. Nó gắn vào `base` nút `CopySlices`, nghĩa là: lấy giá trị cũ, thay phần thuộc view bằng kết quả mới. [B3](../b-torch/03-in-place.md)

??? question "19. Viết `autograd.Function` cần lưu ý gì?"
    Giữ tensor bằng `save_for_backward`, không gán thẳng vào `ctx`. Hàm `backward` phải trả đúng một gradient cho mỗi input của `forward`, và trả `None` cho input không cần gradient. Viết xong thì kiểm tra bằng `gradcheck` với float64. [B4](../b-torch/04-hook-custom.md)

??? question "20. Checkpointing đổi cái gì lấy cái gì?"
    Đổi thời gian lấy bộ nhớ. Ta không giữ activation bên trong mỗi đoạn, tới lúc backward thì chạy lại forward của đoạn đó. Với $n$ lớp chia thành khoảng $\sqrt n$ đoạn, bộ nhớ activation giảm từ cỡ $n$ xuống cỡ $\sqrt n$, và tốn thêm khoảng một lượt forward. Khi chạy lại phải khôi phục trạng thái ngẫu nhiên, để Dropout ra đúng mask cũ. [B4](../b-torch/04-hook-custom.md)

??? question "21. Gradient của $C=AB$?"
    Gọi $\bar C$ là gradient của loss theo $C$, cùng shape với $C$. Gradient theo $A$ là $\bar C$ nhân $B$ chuyển vị: $\bar A=\bar CB^\top$. Gradient theo $B$ là $A$ chuyển vị nhân $\bar C$: $\bar B=A^\top\bar C$. Quên thì tìm lại bằng shape: gradient theo $A$ phải cùng shape với $A$, và thường chỉ có một cách ghép $\bar C$ với $B$ cho ra shape đó. [A4](../a-dao-ham/04-vjp-hay-gap.md)

??? question "22. Gradient của softmax với cross-entropy theo logits?"
    Bằng $p-y$: xác suất mô hình dự đoán trừ đi nhãn viết dạng one-hot. Ví dụ dự đoán $(0.7,\,0.2,\,0.1)$ mà lớp đúng là lớp đầu thì gradient là $(-0.3,\,0.2,\,0.1)$. Khi viết code nên dùng hàm gộp cả softmax và log, nhận thẳng logits. Tính riêng từng bước thì dễ gặp tràn số hoặc $\ln0$. [A4](../a-dao-ham/04-vjp-hay-gap.md)

??? question "23. Straight-through estimator là gì?"
    Là mẹo cho các hàm có đạo hàm bằng 0 hầu hết mọi nơi, như làm tròn hay lấy dấu. Forward vẫn dùng hàm đó, còn backward coi như nó không có mặt và cho gradient đi thẳng qua. Viết gọn: `x + (round(x) - x).detach()`. [B4](../b-torch/04-hook-custom.md)

## 3. Module, optimizer, huấn luyện

??? question "24. `parameter`, `buffer`, thuộc tính thường khác nhau thế nào?"
    Parameter được optimizer cập nhật, và có trong `state_dict`. Buffer không được học, nhưng vẫn có trong `state_dict` và vẫn theo mô hình sang GPU, ví dụ running mean của BatchNorm. Tensor gán làm thuộc tính thường thì mô hình không quản lý: không được học, không được lưu, không theo sang GPU. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "25. `model.eval()` làm gì?"
    Đặt `training=False` cho mọi module con. Khi đó Dropout không bỏ phần tử nào nữa, còn BatchNorm dùng running mean thay cho trung bình của batch. `eval()` không tắt gradient. Muốn tắt gradient thì dùng `no_grad()`. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "26. Adam và AdamW khác nhau thế nào?"
    Khác ở chỗ đặt weight decay. Adam cộng weight decay vào gradient, nên phần này cũng bị chia cho $\sqrt v$. Hệ quả là tham số có gradient lớn thì bị kéo về 0 yếu hơn mức đã đặt. AdamW trừ weight decay thẳng vào trọng số, tách khỏi phần chia đó, nên mọi tham số bị kéo về 0 theo cùng một tỉ lệ. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "27. Vì sao cần bias correction trong Adam?"
    $m$ và $v$ là trung bình chạy bắt đầu từ 0, nên trong những bước đầu chúng nhỏ hơn giá trị thật. Chia cho $1-\beta^t$ thì bù lại đúng phần thiếu đó. Khi $t$ lớn, mẫu số gần bằng 1 nên việc sửa không còn tác dụng. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "28. Clip gradient đặt ở đâu? Với `GradScaler` thì sao?"
    Đặt sau `backward()` và trước `step()`. Nếu dùng `GradScaler` thì gradient đang bị nhân lên một hệ số lớn, nên phải gọi `scaler.unscale_(optimizer)` trước rồi mới clip. Nếu không, ngưỡng clip bị so với con số đã phóng to. [B5](../b-torch/05-vong-huan-luyen.md)

??? question "29. Mỗi tham số tốn bao nhiêu byte khi huấn luyện bằng Adam, float32?"
    16 byte: 4 cho trọng số, 4 cho gradient, và 8 cho hai mảng $m$, $v$ của Adam. Con số này chưa gồm activation. [D3](../d-so-sanh/03-toc-do-bo-nho.md)

??? question "30. BatchNorm và LayerNorm khác nhau thế nào?"
    BatchNorm chuẩn hóa từng kênh, tính trung bình qua các mẫu trong batch. Vì vậy nó phụ thuộc vào batch, phải lưu running mean, và chạy khác nhau giữa train và eval. LayerNorm chuẩn hóa trong từng mẫu, không cần biết các mẫu khác. Transformer dùng LayerNorm vì độ dài câu thay đổi và batch có thể nhỏ. [B5](../b-torch/05-vong-huan-luyen.md)

## 4. Bên dưới PyTorch

??? question "31. Dispatcher làm gì?"
    Khi gọi một phép như `a * b`, dispatcher chọn hàm C++ nào sẽ chạy. Nó tra một bảng theo tên phép và *khóa*. Khóa cho biết tensor nằm trên CPU hay GPU, có cần autograd hay autocast không. Các khóa được xử lý theo thứ tự: autocast, autograd, version counter và view, cuối cùng mới tới CPU hoặc CUDA để tính thật. Mỗi lớp làm phần việc của mình rồi gọi lớp kế. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "32. Vì sao đo thời gian trên GPU phải `synchronize`?"
    Vì gọi một phép trên GPU chỉ là xếp việc vào hàng đợi rồi trả về ngay, GPU chạy sau. Nếu không gọi `synchronize` để đợi GPU làm xong thì ta chỉ đo được thời gian xếp việc. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "33. Thiết bị `meta` để làm gì?"
    Tensor trên thiết bị `meta` chỉ có shape và kiểu số, không có dữ liệu. Nó dùng để dựng khung một mô hình rất lớn mà không tốn bộ nhớ, hoặc để tính thử shape của output. [B6](../b-torch/06-duong-di-cua-mot-op.md)

??? question "34. Kể các chặng của `torch.compile`."
    Có bốn chặng. Đầu tiên TorchDynamo đọc bytecode của hàm để lấy ra đồ thị các phép tính. Kế đó AOTAutograd tạo sẵn đồ thị backward. Tiếp theo, các phép phức tạp được tách thành những phép cơ bản hơn. Cuối cùng TorchInductor gộp các phép lại và sinh ra kernel. [B7](../b-torch/07-torch-compile.md)

??? question "35. Graph break là gì? Tìm bằng cách nào?"
    Là chỗ Dynamo gặp đoạn code không đưa vào đồ thị được, nên phải cắt đồ thị làm hai và để Python chạy đoạn ở giữa. Bị cắt nhiều thì mất cơ hội tối ưu. Tìm bằng cách đặt `fullgraph=True` để nó báo lỗi ngay, hoặc chạy với `TORCH_LOGS="graph_breaks"` để in ra từng chỗ. [B7](../b-torch/07-torch-compile.md)

??? question "36. Guard là gì?"
    Là các điều kiện mà bản đã biên dịch dựa vào: kiểu số, shape, giá trị của biến Python. Trước mỗi lần gọi, `torch.compile` kiểm tra lại các điều kiện này. Có điều kiện sai thì bản cũ không dùng được, phải biên dịch bản mới. [B7](../b-torch/07-torch-compile.md)

??? question "37. Fusion giúp gì?"
    Fusion gộp nhiều phép từng phần tử thành một kernel. Tính `(a * b + c).relu()` riêng lẻ thì phải đọc và ghi cả mảng ba lượt, gộp lại thì chỉ một lượt. Lợi chính là bớt đọc ghi bộ nhớ, vì đó thường là phần chậm nhất của các phép này. [B7](../b-torch/07-torch-compile.md)

## 5. JAX

??? question "38. Trace là gì?"
    JAX chạy hàm một lần, nhưng thay input bằng tracer: vật chỉ có shape và kiểu số, không có giá trị. Mỗi phép áp lên tracer được ghi lại. Kết quả là jaxpr, bản ghi mọi phép tính của hàm. [C2](../c-jax/02-trace-jaxpr.md)

??? question "39. Vì sao `if x > 0` lỗi trong `jit` mà `if x.shape[0] > 0` thì không?"
    Lúc trace, JAX biết shape nhưng không biết giá trị. `x.shape[0]` là một số nguyên bình thường nên `if` chạy được. `x > 0` thì chưa có giá trị, nên không biết đi nhánh nào và JAX báo lỗi. [C2](../c-jax/02-trace-jaxpr.md)

??? question "40. Khi nào `jit` biên dịch lại?"
    Khi shape, kiểu số, cấu trúc pytree, giá trị static, hoặc chính hàm được truyền vào thay đổi. Ít gặp hơn: số Python đổi thành mảng (`weak_type`), hoặc mảng được chia lên thiết bị theo cách khác. [C3](../c-jax/03-jit.md)

??? question "41. `static_argnums` dùng khi nào?"
    Khi hàm cần biết **giá trị** của tham số ngay lúc trace, chẳng hạn để dùng trong `range`, trong `if`, hoặc làm shape. Mỗi giá trị khác nhau phải biên dịch một lần, nên chỉ dùng cho thứ ít thay đổi. Giá trị đó cũng phải hash được. [C3](../c-jax/03-jit.md)

??? question "42. `scan` hơn vòng `for` ở chỗ nào?"
    Khi trace, vòng `for` của Python bị trải ra hết: lặp 1000 lần thì jaxpr dài gấp 1000 lần và biên dịch rất lâu. `scan` chỉ là một phép duy nhất, chứa phần thân được ghi một lần, dù lặp bao nhiêu bước. [C3](../c-jax/03-jit.md)

??? question "43. Vì sao `while_loop` không lấy gradient ngược được?"
    Muốn đi ngược thì phải giữ giá trị trung gian của mọi bước. `while_loop` chạy tới khi điều kiện sai, nên lúc biên dịch không biết có bao nhiêu bước, và không biết phải dành bao nhiêu bộ nhớ. Biết trước số bước thì dùng `scan`. [C3](../c-jax/03-jit.md)

??? question "44. `jax.grad` hoạt động thế nào?"
    Gồm hai bước. Bước một là *linearize*: chạy forward mode, giá trị của hàm thì tính ngay, còn các phép tính trên mức nhích của input (tangent) thì ghi lại thành một chương trình nhỏ. Chương trình này luôn tuyến tính. Bước hai là *transpose*: đi ngược chương trình đó từ output về input, và kết quả là gradient. Nhờ vậy JAX chỉ cần quy tắc forward mode cho từng phép. [C5](../c-jax/05-grad.md)

??? question "45. `vmap` có phải là vòng lặp không?"
    Không. `vmap` thay từng phép trong hàm bằng bản xử lý cả batch, theo một quy tắc gọi là batching rule. Ví dụ, tích vô hướng của hai vector thành một phép nhân ma trận với vector. Vì vậy nó nhanh như code viết sẵn cho batch. [C4](../c-jax/04-tu-viet-jax.md)

??? question "46. Vì sao JAX dùng key tường minh cho số ngẫu nhiên?"
    Bộ sinh số kiểu numpy giữ một trạng thái ẩn và sửa nó sau mỗi lần gọi. Đó là side effect, không hợp với hàm thuần mà JAX cần để trace. Với key tường minh, cùng key thì luôn ra cùng số, nên dễ lặp lại kết quả và dễ chạy song song. [C1](../c-jax/01-ham-thuan.md)

??? question "47. Pytree là gì?"
    Là cấu trúc lồng nhau gồm dict, list, tuple, có mảng ở tận cùng, ví dụ dict chứa tham số của từng lớp. Mọi phép biến đổi của JAX đều nhận và trả pytree, nên `grad` theo một dict tham số sẽ trả về một dict gradient cùng cấu trúc. [C1](../c-jax/01-ham-thuan.md)

??? question "48. Leaked tracer là gì?"
    Là một tracer bị cất ra ngoài hàm trong lúc trace, ví dụ gán vào biến toàn cục, rồi bị đem dùng sau khi trace đã xong. Lúc đó tracer không còn ý nghĩa và JAX báo lỗi. Cách sửa là trả giá trị đó về như một kết quả của hàm. [C2](../c-jax/02-trace-jaxpr.md)

??? question "49. `donate_argnums` làm gì?"
    Cho phép XLA ghi kết quả đè lên bộ nhớ của input. Hay dùng cho tham số và trạng thái optimizer, để không phải giữ cả bản cũ lẫn bản mới cùng lúc. Sau lần gọi, mảng đã đưa vào không dùng lại được nữa. [C3](../c-jax/03-jit.md)

??? question "50. Tính gradient từng mẫu thế nào?"
    Lấy gradient của loss trên **một** mẫu, rồi dùng `vmap` cho cả batch: `jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))(params, xs, ys)`. Trong `in_axes`, `None` nghĩa là mọi mẫu dùng chung `params`, số 0 nghĩa là `xs` và `ys` được tách theo trục đầu. [C6](../c-jax/06-ghep-bien-doi.md)

## 6. Nhiều GPU và tình huống

??? question "51. DDP hoạt động thế nào?"
    Mỗi GPU chạy một tiến trình, giữ một bản mô hình đầy đủ và nhận một phần dữ liệu riêng. DDP gắn hook vào `AccumulateGrad`. Khi gradient của một nhóm tham số đã xong, nó all-reduce nhóm đó ngay trong lúc backward vẫn chạy. Cuối cùng mọi GPU có cùng gradient, nên cập nhật giống nhau. [D4](../d-so-sanh/04-nhieu-gpu.md)

??? question "52. FSDP khác DDP thế nào?"
    Với DDP, mỗi GPU giữ đủ mô hình. FSDP chia tham số, gradient và trạng thái optimizer cho các GPU. Tới lớp nào thì các GPU mới gom đủ tham số của lớp đó, tính xong lại bỏ. Phải trao đổi nhiều hơn, nhưng chứa được mô hình lớn hơn nhiều. [D4](../d-so-sanh/04-nhieu-gpu.md)

??? question "53. Loss là `nan`. Làm gì đầu tiên?"
    Trước hết xác định `nan` xuất hiện ở forward hay backward, và ngay từ bước đầu hay sau một lúc. Sau đó tìm đúng phép gây ra nó: PyTorch có `torch.autograd.set_detect_anomaly(True)`, JAX có `jax.config.update("jax_debug_nans", True)`. [D2](../d-so-sanh/02-tim-loi.md)

??? question "54. Bộ nhớ GPU tăng dần qua từng bước. Nghi gì?"
    Nghi có tensor còn nối với đồ thị cũ, nên đồ thị đó không được giải phóng. Tăng nhanh thì thường là gom output hoặc `loss` chưa qua backward vào một list, như vòng đánh giá quên `no_grad()`. Tăng rất chậm thì có thể là cộng dồn `loss` thay vì `loss.item()`. [B2](../b-torch/02-do-thi-autograd.md)

??? question "55. Trước khi chạy huấn luyện dài thì thử gì?"
    Ba phép thử rẻ. Một, xem loss lúc đầu có gần $\ln C$ không, với $C$ là số lớp. Hai, cho mô hình học thuộc một batch nhỏ, loss phải xuống gần 0. Ba, sửa một input rồi xem output nào đổi, để chắc rằng thông tin không rò giữa các mẫu hay từ token tương lai. [D2](../d-so-sanh/02-tim-loi.md)
