# PyTorch và JAX từ bên trong

Bài giảng tiếng Việt để ôn PyTorch và JAX cho phỏng vấn, bằng cách tìm hiểu cơ chế bên trong: đồ thị tính toán được dựng thế nào, gradient chạy ngược ra sao, `torch.compile` và `jax.jit` thật ra làm gì.

**Đọc trên web:** https://tuandung222.github.io/torch-jax-foundations/

- **22 bài học** trong bốn phần: đạo hàm trên đồ thị, PyTorch, JAX, so sánh và tình huống. Mỗi bài có câu hỏi dự đoán, ví dụ số nhỏ, code chạy được, phần hiểu sai thường gặp, câu hỏi phỏng vấn và bài tập có lời giải.
- **Hai thư viện thu nhỏ, tự viết bằng numpy:** `mini.tape` là autograd (phần tính gradient tự động) kiểu PyTorch, `mini.trace` là JAX thu nhỏ có `jvp`, `vmap`, `jit`, `grad`. Cả hai được test đối chiếu với thư viện thật.
- **Phần phỏng vấn:** 55 câu hỏi nhanh, 15 bài code có test tự chấm, và ba buổi phỏng vấn thử kèm thang chấm.

Mọi kết quả in trong bài là kết quả chạy thật với `torch 2.16.0` và `jax 0.12.2`, và được GitHub tự chạy kiểm tra lại sau mỗi lần cập nhật.

## Bắt đầu

Cần Python 3.12 hoặc 3.13 và [`uv`](https://docs.astral.sh/uv/) (công cụ cài thư viện Python, dùng thay `pip`). Không cần GPU.

```bash
uv sync
```

Xem bài giảng tại http://127.0.0.1:8000:

```bash
uv run mkdocs serve
```

Chấm bài làm trong `katas/bai_lam.py` (bài nào chưa làm thì bỏ qua, không tính là sai):

```bash
uv run pytest katas
```

Chạy lại mọi đoạn code trong bài:

```bash
uv run pytest
```

## Cấu trúc

```text
docs/                      bài giảng (MkDocs)
src/mini/tape.py           autograd kiểu PyTorch
src/mini/trace.py          JAX thu nhỏ
katas/bai_lam.py           khung bài code
katas/solutions/           lời giải mẫu
tests/                     đối chiếu hai thư viện thu nhỏ với thư viện thật, và code trong bài với kết quả in ra
scripts/dien_ket_qua.py    chạy code trong bài rồi điền kết quả
scripts/ve_hinh.py         vẽ lại các hình
```

## Báo lỗi

Mở issue kèm tên bài và đoạn code chạy ra kết quả khác. Nhớ ghi phiên bản `torch` và `jax`.

## Giấy phép

[CC BY 4.0](LICENSE).
