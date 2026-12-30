# E2. Bài code trực tiếp

!!! abstract "Cách làm"
    15 bài, mỗi bài 5 đến 20 phút, có test tự chấm.

    1. Mở `katas/bai_lam.py`, viết vào hàm tương ứng.
    2. Chạy test của bài đó, ví dụ bài 05:

        ```bash
        uv run pytest katas -k 05
        ```

    3. Bí thì mở gợi ý. Xong hoặc hết giờ thì mới xem lời giải.

    Khi luyện phỏng vấn, hãy **bấm giờ** và **nói to** điều đang nghĩ. Người chấm nhìn cách đi tới lời giải nhiều hơn là tốc độ gõ.

Trình tự nên theo khi nhận một đề: nhắc lại đề và hỏi chỗ chưa rõ, nói shape của input và output, viết bản đơn giản nhất chạy được, tự thử với số nhỏ, rồi mới tối ưu.

| Bài | Nội dung | Phút | Thư viện |
|---|---|---:|---|
| 01 | Autograd cho số | 20 | Python |
| 02 | `unbroadcast` | 5 | numpy |
| 03 | Cross-entropy từ logits | 10 | PyTorch |
| 04 | LayerNorm | 5 | PyTorch |
| 05 | Causal self-attention | 15 | PyTorch |
| 06 | AdamW | 15 | PyTorch |
| 07 | `autograd.Function` cho lớp tuyến tính | 10 | PyTorch |
| 08 | Checkpointing đúng với Dropout | 20 | PyTorch |
| 09 | Đếm phép tính bằng interpreter | 15 | `mini.trace` |
| 10 | KV cache | 20 | PyTorch |
| 11 | Chuẩn gradient từng mẫu | 10 | JAX |
| 12 | RNN bằng `scan` | 10 | JAX |
| 13 | Không biên dịch lại | 15 | JAX |
| 14 | Trị riêng lớn nhất của Hessian | 15 | JAX |
| 15 | Gradient accumulation với padding | 10 | PyTorch |

Chỉ có một buổi thì làm 01, 03, 05, 06 và 13.

## Bài 01. Autograd cho số

`kata_01_autograd_so`, 20 phút. Lớp hỗ trợ `+`, `*`, `exp()`, `log()` và `backward()`. Test gồm một biểu thức có biến dùng lại, cross-entropy của ba logits, và một đồ thị dài 3000 nút.

**Người chấm để ý:** `+=` chứ không phải `=`; xếp thứ tự trước khi đi ngược; không đệ quy.

??? tip "Gợi ý"
    Bắt đầu với `+` và `*`, thử ngay $d=ab+a$. Đồ thị dài làm hỏng cách nào của topological sort?

??? success "Lời giải"
    Bài liên quan: [A3](../a-dao-ham/03-tu-viet-autograd.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_01"
    ```

## Bài 02. `unbroadcast`

`kata_02_unbroadcast`, 5 phút. Đưa gradient về đúng shape của input đã bị broadcast. Có cả trường hợp trục cỡ 1 và input là số.

**Người chấm để ý:** Xử lý đúng shape `()`; không cộng nhầm trục vốn đã bằng 1.

??? tip "Gợi ý"
    Làm hai bước: cộng các trục thêm ở phía trước, rồi cộng các trục cỡ 1 bị kéo ra. Bước nào cần `keepdims`?

??? success "Lời giải"
    Bài liên quan: [A3](../a-dao-ham/03-tu-viet-autograd.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_02"
    ```

## Bài 03. Cross-entropy từ logits

`kata_03_cross_entropy`, 10 phút. Ổn định với logits lớn, bỏ qua các vị trí có nhãn `ignore_index`. Không gọi `cross_entropy`, `log_softmax`, `logsumexp`.

**Người chấm để ý:** Biết vì sao phải gộp softmax với log; dùng `gather` thay vì vòng lặp.

??? tip "Gợi ý"
    Trừ giá trị lớn nhất trước khi lấy mũ. Chia cho số vị trí **thật**, không phải cho $N$.

??? success "Lời giải"
    Bài liên quan: [A4](../a-dao-ham/04-vjp-hay-gap.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_03"
    ```

## Bài 04. LayerNorm

`kata_04_layer_norm`, 5 phút. Trung bình và phương sai trên trục cuối, rồi nhân và cộng tham số học được.

**Người chấm để ý:** `unbiased=False`; $\varepsilon$ trong căn; `keepdim=True`.

??? tip "Gợi ý"
    Phương sai chia cho $n$ hay $n-1$? $\varepsilon$ nằm trong hay ngoài căn?

??? success "Lời giải"
    Bài liên quan: [B5](../b-torch/05-vong-huan-luyen.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_04"
    ```

## Bài 05. Causal self-attention

`kata_05_attention`, 15 phút. Multi-head, có causal mask, chỉ dùng phép nhân ma trận và softmax.

**Người chấm để ý:** `transpose` rồi mới `reshape`; $-\infty$ trước softmax; chia cho $\sqrt d$ của **một head**.

??? tip "Gợi ý"
    Nói shape từng bước trước khi gõ. Kiểm tra bằng cách sửa token cuối rồi xem các token trước có đổi không.

??? success "Lời giải"
    Bài liên quan: [D1](../d-so-sanh/01-cung-mot-mang.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_05"
    ```

## Bài 06. AdamW

`kata_06_adam`, 15 phút. Cho cùng kết quả với `torch.optim.AdamW`. Có một tham số không bao giờ nhận gradient, và một tham số chỉ bắt đầu nhận từ bước 3.

**Người chấm để ý:** Bias correction với số bước đếm **riêng cho từng tham số**; tách weight decay; bỏ qua tham số có `.grad` là `None`; tham số vẫn là leaf.

??? tip "Gợi ý"
    Weight decay nhân thẳng vào trọng số, trước bước Adam. Nhớ `no_grad` và sửa tại chỗ.

??? success "Lời giải"
    Bài liên quan: [B5](../b-torch/05-vong-huan-luyen.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_06"
    ```

## Bài 07. `autograd.Function` cho lớp tuyến tính

`kata_07_linear`, 10 phút. Tự viết backward của `x @ w + b`. Test dùng `gradcheck`.

**Người chấm để ý:** Dùng `save_for_backward`; không giữ thứ không cần (`b`); xem `needs_input_grad`.

??? tip "Gợi ý"
    Đổi lớp trong khung thành lớp con của `torch.autograd.Function`. Gradient của `b` phải cộng theo trục batch.

??? success "Lời giải"
    Bài liên quan: [B4](../b-torch/04-hook-custom.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_07"
    ```

## Bài 08. Checkpointing đúng với Dropout

`kata_08_checkpoint`, 20 phút. Không giữ activation, tính lại lúc backward. Có ai đó rút số ngẫu nhiên ở giữa forward và backward.

**Người chấm để ý:** Chạy lại trong `enable_grad`; tách `x` khỏi đồ thị cũ; trả gradient cho đúng input.

??? tip "Gợi ý"
    Lưu `torch.get_rng_state()` ở forward. Trong backward, `fork_rng` để không làm hỏng trạng thái ngẫu nhiên bên ngoài.

??? success "Lời giải"
    Bài liên quan: [B4](../b-torch/04-hook-custom.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_08"
    ```

## Bài 09. Đếm phép tính bằng interpreter

`kata_09_dem_phep_tinh`, 15 phút. Dùng `mini.trace`: trả về mỗi loại phép được chạy mấy lần, kể cả khi hàm nằm trong `grad`.

**Người chấm để ý:** Hiểu interpreter nào thấy phép nào.

??? tip "Gợi ý"
    Viết một interpreter, tức object có hàm `run` như ở bài C4 mục 2. Mỗi lần `run` được gọi thì tăng bộ đếm, rồi chuyển phép đó cho tầng dưới làm. Muốn đếm được cả các phép do `grad` sinh ra thì bộ đếm phải nằm **dưới** tầng của `grad`, nghĩa là bật bộ đếm trước rồi mới gọi hàm. Trong test, hàm dùng `mj.mul(x, y)` thay cho `x * y`, vì `*` giữa hai số Python thường không đi qua `bind` nên không đếm được.

??? success "Lời giải"
    Bài liên quan: [C4](../c-jax/04-tu-viet-jax.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_09"
    ```

## Bài 10. KV cache

`kata_10_kv_cache`, 20 phút. Đưa câu vào từng cụm token, kết quả phải trùng với đưa cả câu một lần.

**Người chấm để ý:** Mask đúng khi cụm có nhiều hơn một token; biết vì sao không cần giữ $Q$.

??? tip "Gợi ý"
    Ghép $K$, $V$ cũ với mới theo trục token. Mask bây giờ có cỡ `(T mới, T tổng)`: hàng $i$ được nhìn tới cột nào?

??? success "Lời giải"
    Bài liên quan: [D1](../d-so-sanh/01-cung-mot-mang.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_10"
    ```

## Bài 11. Chuẩn gradient từng mẫu

`kata_11_chuan_tung_mau`, 10 phút. Với JAX. `params` là pytree lồng nhau.

**Người chấm để ý:** `in_axes` đúng; làm việc được với pytree bất kỳ.

??? tip "Gợi ý"
    `vmap` của `grad`, rồi gom qua các leaf. Căn bậc hai lấy sau khi cộng hết.

??? success "Lời giải"
    Bài liên quan: [C6](../c-jax/06-ghep-bien-doi.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_11"
    ```

## Bài 12. RNN bằng `scan`

`kata_12_rnn_scan`, 10 phút. Trả về trạng thái cuối và mọi trạng thái. Test kiểm tra jaxpr có `scan` và không bị trải ra.

**Người chấm để ý:** Biết `scan` khác vòng `for` ở thời gian biên dịch.

??? tip "Gợi ý"
    Hàm của `scan` trả hai thứ: trạng thái mới và output của bước. Ở đây chúng bằng nhau.

??? success "Lời giải"
    Bài liên quan: [C3](../c-jax/03-jit.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_12"
    ```

## Bài 13. Không biên dịch lại

`kata_13_trung_binh_dau`, 15 phút. Trung bình `n` phần tử đầu của một dãy có độ dài thay đổi. Gọi nhiều lần với độ dài khác nhau, chỉ được biên dịch một lần.

**Người chấm để ý:** Biết việc đệm phải làm ngoài `jit`; không cho `n` thành static.

??? tip "Gợi ý"
    Shape phải cố định: đệm **trước khi** vào `jit`. `n` là giá trị thường, dùng mask thay cho cắt lát.

??? success "Lời giải"
    Bài liên quan: [C3](../c-jax/03-jit.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_13"
    ```

## Bài 14. Trị riêng lớn nhất của Hessian

`kata_14_tri_rieng_lon_nhat`, 15 phút. Power iteration với tích Hessian và vector.

**Người chấm để ý:** Không tạo ma trận $H$; giữ đúng dấu.

??? tip "Gợi ý"
    $Hv$ là JVP của gradient. Trị riêng có thể âm, nên cuối cùng lấy $v^\top Hv$ thay vì $\lVert Hv\rVert$.

??? success "Lời giải"
    Bài liên quan: [C6](../c-jax/06-ghep-bien-doi.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_14"
    ```

## Bài 15. Gradient accumulation với padding

`kata_15_tich_luy`, 10 phút. Batch được chia thành nhiều phần, mỗi phần có số token thật khác nhau vì có padding. Gradient cộng dồn qua các phần phải bằng gradient khi chạy cả batch một lần.

**Người chấm để ý:** Đếm token trước; `reduction="sum"` rồi chia tổng.

??? tip "Gợi ý"
    Chia loss cho số phần là **sai** ở đây. Phải chia cho cái gì?

??? success "Lời giải"
    Bài liên quan: [B5](../b-torch/05-vong-huan-luyen.md).

    ```python
    --8<-- "katas/solutions/bai_mau.py:kata_15"
    ```
