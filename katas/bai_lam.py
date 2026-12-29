"""15 bài code trực tiếp. Viết lời giải vào đây, rồi chạy ``uv run pytest katas``.

Đề bài, gợi ý và lời giải: trang E2 của bài giảng. Chạy một bài: ``uv run pytest katas -k 05``.
"""


class kata_01_autograd_so:
    """Autograd cho số: ``+``, ``*``, ``exp()``, ``log()``, ``backward()``, thuộc tính ``grad``."""

    def __init__(self, data):
        raise NotImplementedError


def kata_02_unbroadcast(grad, shape):
    """Cộng ``grad`` (numpy) dọc các trục đã bị broadcast để về đúng ``shape``."""
    raise NotImplementedError


def kata_03_cross_entropy(logits, target, ignore_index=-100):
    """logits (N, C), target (N,). Trung bình trên các vị trí khác ``ignore_index``."""
    raise NotImplementedError


def kata_04_layer_norm(x, weight, bias, eps=1e-5):
    """Như ``torch.nn.functional.layer_norm`` trên trục cuối."""
    raise NotImplementedError


def kata_05_attention(x, qkv, out, heads):
    """Causal self-attention. x (B, T, dim), qkv (dim, 3 * dim), out (dim, dim)."""
    raise NotImplementedError


class kata_06_adam:
    """AdamW, cùng kết quả với ``torch.optim.AdamW``."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError


class kata_07_linear:
    """Đổi thành ``torch.autograd.Function`` tính x @ w + b, tự viết backward."""

    @staticmethod
    def apply(x, w, b):
        raise NotImplementedError


def kata_08_checkpoint(run, x):
    """Chạy ``run(x)`` không giữ activation, tính lại khi backward. Phải đúng cả với Dropout."""
    raise NotImplementedError


def kata_09_dem_phep_tinh(f, *args):
    """Chạy ``f(*args)`` bằng mini.trace, trả về dict: tên phép -> số lần."""
    raise NotImplementedError


def kata_10_kv_cache(x, qkv, out, heads, cache=None):
    """Như kata 05, trả ``(kết quả, cache mới)``. ``cache`` là (k, v) của các token trước."""
    raise NotImplementedError


def kata_11_chuan_tung_mau(loss, params, xs, ys):
    """Chuẩn của gradient từng mẫu, shape (N,). ``loss(params, x, y)`` cho một mẫu."""
    raise NotImplementedError


def kata_12_rnn_scan(params, h0, xs):
    """h = tanh(W h + U x + b) bằng ``lax.scan``. Trả (h cuối, mọi h)."""
    raise NotImplementedError


def kata_13_trung_binh_dau(x, n, max_len=128):
    """Trung bình ``n`` phần tử đầu của ``x``. Dù độ dài x và n thay đổi, chỉ biên dịch một lần."""
    raise NotImplementedError


def kata_14_tri_rieng_lon_nhat(f, x, key, steps=100):
    """Trị riêng có trị tuyệt đối lớn nhất của Hessian của f tại x, không tạo ma trận Hessian."""
    raise NotImplementedError


def kata_15_tich_luy(model, chunks, ignore_index=-100):
    """Gradient accumulation: ``.grad`` phải bằng gradient khi chạy cả batch một lần."""
    raise NotImplementedError
