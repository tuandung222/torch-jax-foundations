# D4. Nhiều GPU

!!! abstract "Học xong bài này"
    - Chứng minh được trung bình gradient của các GPU bằng gradient của batch lớn, và khi nào thì không bằng.
    - Tự viết DDP trong vài dòng, rồi hiểu bản thật làm khác ở đâu.
    - Phân biệt DDP, FSDP, tensor parallelism, pipeline parallelism.

    **Cần biết trước:** bài [B2](../b-torch/02-do-thi-autograd.md), [B4](../b-torch/04-hook-custom.md) mục 1, [C7](../c-jax/07-huan-luyen.md) mục 3.

    **Cách đọc:** mục 1 đến 3 cho mọi người. Mục 4 cho vị trí huấn luyện mô hình lớn.

!!! predict "Dự đoán trước khi đọc"
    1. 4 GPU, mỗi GPU 8 mẫu, learning rate giữ nguyên. Một bước tương đương với batch bao nhiêu trên một GPU?
    2. DDP gửi gradient sau khi backward xong, hay trong lúc backward đang chạy?

## 1. Chia dữ liệu, cộng gradient

Hai mẫu ở bài [C6](../c-jax/06-ghep-bien-doi.md) có gradient $-4$ và $-12$. Một GPU xử lý cả hai với loss trung bình thì được $-8$. Hai GPU, mỗi cái một mẫu: GPU 0 có $-4$, GPU 1 có $-12$. Lấy trung bình: $-8$. Bằng nhau.

Lý do là gradient của tổng bằng tổng các gradient. Vậy 4 GPU, mỗi cái 8 mẫu, tương đương một bước với batch **32**. Có hai điều kiện:

- Mỗi GPU có **số mẫu bằng nhau** (với mô hình ngôn ngữ: số token được tính loss bằng nhau). Nếu không, trung bình của các trung bình khác với trung bình chung.
- Mô hình không trộn các mẫu với nhau. BatchNorm vi phạm điều này, nên có `SyncBatchNorm`.

Phép cộng gradient giữa các GPU rồi ai cũng nhận tổng gọi là **all-reduce**. Những phép mà **mọi** GPU phải cùng gọi thì mới chạy xong, như all-reduce, gọi chung là phép **collective**. Cách làm thường dùng xếp các GPU thành vòng tròn, chia gradient thành nhiều mảnh, và mỗi GPU chỉ gửi cho người kế bên. Lượng dữ liệu mỗi GPU phải gửi là khoảng **hai lần** cỡ gradient, gần như không phụ thuộc có bao nhiêu GPU (chứng minh ở bài tập 3).

## 2. Tự viết, rồi so với DDP

Chạy được trên laptop: hai **tiến trình** (hai chương trình Python độc lập) trao đổi qua `gloo`, thư viện truyền dữ liệu cho CPU. Trên GPU thì dùng `nccl`.

Ba dòng lạ trong đoạn code: `mp.spawn` mở hai tiến trình, mỗi cái chạy hàm `worker` với một `rank` riêng (0 hoặc 1). `init_process_group` để hai tiến trình tìm thấy nhau, ở đây qua một file chung. `dist.all_reduce(t)` thay `t` bằng tổng của `t` trên mọi tiến trình.

```python
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.functional import mse_loss
from torch.nn.parallel import DistributedDataParallel


def worker(rank, world, folder):  # rank: số thứ tự của tiến trình, world: tổng số tiến trình
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/sync", rank=rank, world_size=world
    )
    torch.manual_seed(0)  # cùng seed nên mọi tiến trình có cùng mô hình và dữ liệu
    x, y, model = torch.randn(8, 3), torch.randn(8, 1), torch.nn.Linear(3, 1)
    mse_loss(model(x), y).backward()
    whole = model.weight.grad.clone()  # đáp án: gradient của cả batch 8

    model.zero_grad()
    mine = slice(rank * 4, rank * 4 + 4)  # mỗi tiến trình 4 mẫu
    mse_loss(model(x[mine]), y[mine]).backward()
    alone = torch.allclose(model.weight.grad, whole)
    for p in model.parameters():  # đây là DDP tự viết
        dist.all_reduce(p.grad)
        p.grad /= world
    by_hand = torch.allclose(model.weight.grad, whole)

    model.zero_grad()
    ddp = DistributedDataParallel(model)
    mse_loss(ddp(x[mine]), y[mine]).backward()  # không gọi all_reduce ở đâu cả
    if rank == 0:
        print("trước khi cộng:", alone, "| tự viết:", by_hand)
        print("DDP:", torch.allclose(model.weight.grad, whole))
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(worker, args=(2, folder), nprocs=2)
```

```text
trước khi cộng: False | tự viết: True
DDP: True
```

Đọc kết quả:

- `trước khi cộng: False`: gradient từ 4 mẫu của riêng mình khác gradient của cả batch 8.
- `tự viết: True`: sau `all_reduce` rồi chia 2 thì bằng.
- `DDP: True`: không gọi `all_reduce` mà vẫn bằng, vì DDP đã làm việc đó bên trong `backward()`.

## 3. DDP thật làm khác ở đâu

Bản tự viết đợi backward xong rồi mới gửi. Trong lúc gửi, GPU ngồi chơi. Đó là đáp án câu dự đoán thứ hai: DDP gửi **trong lúc** backward đang chạy.

Cách làm dùng đúng những gì đã học. Nhớ lại bài B2: gradient của một tham số xong khi nút `AccumulateGrad` của nó chạy, và nút này được ưu tiên cao nhất. DDP gắn hook vào nút đó:

1. Lúc khởi tạo, chia tham số thành các nhóm (*bucket*) cỡ 25 MB, theo thứ tự **ngược** với thứ tự khai báo, vì lớp cuối có gradient trước. Nhóm đầu tiên nhỏ hơn, 1 MB, để việc gửi bắt đầu sớm. Sau bước đầu, DDP xếp lại các nhóm theo thứ tự gradient thật sự tới.
2. Khi backward chạy, mỗi hook báo "tham số này xong rồi". Khi mọi tham số trong một nhóm đã xong, DDP bắt đầu all-reduce ngay cho nhóm đó, không đợi các nhóm khác.
3. Backward đi tiếp các lớp trước trong lúc gradient của lớp sau đang được gửi.
4. Cuối backward, DDP gọi `wait()` cho mọi nhóm, để `step()` không dùng gradient chưa cộng xong. Với `gloo`, CPU dừng lại đợi thật. Với `nccl`, CPU không dừng: nó cứ xếp các phép của `step()` vào hàng đợi của GPU (bài [B6](../b-torch/06-duong-di-cua-mot-op.md) mục 4), và GPU chỉ chạy các phép đó sau khi all-reduce xong. Vì vậy cả hai trường hợp đều dùng đúng gradient đã cộng.

Từ đó giải thích được các hành vi hay làm người dùng bối rối:

- **Tham số không được dùng thì lỗi.** Hook của nó không bao giờ chạy, nhóm không bao giờ đủ. `find_unused_parameters=True` làm DDP đi trước một lượt trên đồ thị để tìm những tham số đó, tốn thêm thời gian.
- **Gradient accumulation nên dùng `no_sync()`.** Bình thường, mỗi lần `backward()` kéo theo một lượt all-reduce. Chạy forward và backward của các phần đầu trong `with ddp.no_sync():` thì gradient chỉ cộng dồn trên từng GPU. Tới phần cuối mới all-reduce một lượt cho tất cả.
- **`DistributedSampler` cần `set_epoch(epoch)`.** Đây là lớp đưa vào DataLoader để mỗi GPU nhận một phần dữ liệu khác nhau. Không gọi `set_epoch` ở đầu mỗi epoch thì epoch nào cũng xáo dữ liệu theo cùng một thứ tự.
- **Lưu mô hình chỉ ở rank 0**, vì mọi bản đều giống nhau. Nhưng đừng đặt một phép collective bên trong `if rank == 0:`. Các tiến trình khác không gọi phép đó, nên rank 0 sẽ đợi mãi.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Trung bình gradient các GPU bằng gradient của batch gộp, khi mỗi GPU có số mẫu bằng nhau.
    2. DDP gắn hook vào `AccumulateGrad`, gom gradient theo nhóm và gửi ngay trong lúc backward.
    3. Mọi tiến trình phải gọi các phép collective theo cùng thứ tự, nếu không thì treo.

**Lần đọc đầu có thể dừng ở đây**, rồi sang phần [E](../e-phong-van/01-cau-hoi-nhanh.md).

---

## 4. Khi một GPU không chứa nổi mô hình

DDP để mỗi GPU giữ **đủ** mô hình. Với 7 tỉ tham số và Adam ở float32 là 112 GB mỗi GPU, không vừa. Có ba hướng chia:

| Cách | Chia cái gì | Mỗi GPU phải gửi | Hợp khi |
|---|---|---|---|
| **ZeRO / FSDP** | tham số, gradient, trạng thái Adam, chia đều cho các GPU | phần tham số mình giữ, để GPU nào cũng có đủ một lớp ngay trước khi tính lớp đó (tính xong thì bỏ), và gradient | lựa chọn đầu tiên khi DDP không vừa |
| **Tensor parallelism** | từng ma trận trọng số, theo hàng hoặc cột | kết quả trung gian ở **mỗi** lớp | các GPU trong cùng một máy, nối nhanh |
| **Pipeline parallelism** | các lớp: GPU 0 giữ lớp 1 đến 8, GPU 1 giữ lớp 9 đến 16... | activation ở ranh giới | mô hình rất sâu, nhiều máy |

Nhẩm cho FSDP với 8 GPU: $112/8=14$ GB mỗi GPU, cộng với tham số đầy đủ của lớp đang tính và activation.

**ZeRO và FSDP là cùng một ý tưởng.** ZeRO là tên trong thư viện DeepSpeed. FSDP (*Fully Sharded Data Parallel*) là bản có sẵn trong PyTorch. ZeRO có ba mức: mức 1 chỉ chia trạng thái Adam, mức 2 chia thêm gradient, mức 3 chia cả tham số. FSDP tương đương mức 3.

Mô hình lớn thật thì ghép nhiều cách: tensor parallelism trong một máy, pipeline giữa các máy, và chia dữ liệu ở ngoài cùng.

**JAX** không có các lớp riêng cho từng cách. Tất cả đều là khai báo sharding khác nhau trên cùng một chương trình (bài [C7](../c-jax/07-huan-luyen.md)): chia dữ liệu theo trục `data`, chia trọng số theo trục `model`, chia trạng thái Adam như tham số.

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Tăng số GPU thì giữ nguyên learning rate."** Batch tổng đã lớn lên, gradient ít nhiễu hơn, nên thường tăng learning rate được. Ví dụ từ 1 lên 4 GPU, batch tổng gấp 4. Với SGD hay thử nhân learning rate với 4, với Adam hay thử nhân với $\sqrt4=2$. Cả hai đi kèm warmup, tức cho learning rate tăng dần từ gần 0 trong những bước đầu. Không có quy tắc đúng cho mọi trường hợp.
    - **"DDP gửi trọng số qua lại mỗi bước."** Nó gửi gradient. Trọng số giống nhau vì bắt đầu giống nhau và được cập nhật giống nhau.
    - **"`DataParallel` là bản đơn giản của DDP."** `DataParallel` chạy một tiến trình nhiều luồng, chép mô hình ở mỗi bước, chậm hơn nhiều. Tài liệu PyTorch khuyên dùng DDP kể cả khi chỉ có một máy.

## 6. Câu hỏi phỏng vấn

??? question "8 GPU chỉ nhanh gấp 5 so với 1 GPU. Tìm nguyên nhân thế nào?"
    Đo riêng thời gian tính và thời gian trao đổi. Tạm tắt đồng bộ bằng `no_sync()`: nhanh hẳn lên thì nghẽn ở trao đổi, và xử lý bằng cách tăng batch mỗi GPU hoặc kiểm tra đường nối giữa các GPU. Nếu vẫn chậm thì có thể do đọc dữ liệu (8 tiến trình tranh một ổ đĩa và số nhân CPU), hoặc có một GPU chậm hơn khiến cả nhóm phải đợi.

??? question "Tính perplexity trên nhiều GPU. Trung bình perplexity của các GPU có đúng không?"
    Không. Perplexity là $\exp$ của loss trung bình trên mỗi token. Cách đúng là all-reduce **tổng** loss và **tổng** số token, lấy tổng loss chia tổng số token, rồi mới lấy $\exp$ một lần. Lấy trung bình perplexity của các GPU thì sai ở hai chỗ. Các GPU có số token khác nhau nhưng lại được tính ngang nhau. Và trung bình của các $\exp$ không bằng $\exp$ của trung bình.

??? question "Clip gradient theo chuẩn với FSDP có gì khác?"
    Mỗi GPU chỉ có một phần gradient, nên chuẩn phải tính qua tất cả: mỗi GPU tính tổng bình phương phần của mình, all-reduce, rồi lấy căn. Với lớp `FullyShardedDataParallel` thì gọi `model.clip_grad_norm_`, không dùng bản thường. Với bản mới `fully_shard`, gradient là `DTensor` (tensor biết mình đang được chia thế nào), nên `torch.nn.utils.clip_grad_norm_` tự tính qua mọi GPU. Với DDP thì bản thường đúng, vì sau backward mọi GPU có gradient đầy đủ giống nhau.

## 7. Bài tập

1. **(Cơ bản)** GPU 0 có 3 mẫu với gradient trung bình $2$, GPU 1 có 1 mẫu với gradient $10$. DDP cho bao nhiêu? Đáp án đúng cho batch 4 mẫu là bao nhiêu?

??? success "Lời giải"
    DDP cho $(2+10)/2=6$. Đúng ra là $(3\times2+10)/4=4$. Có hai cách sửa.

    Cách một: mỗi GPU lấy **tổng** loss của các mẫu mình giữ, all-reduce số mẫu để biết tổng số mẫu là 4, rồi dùng loss bằng tổng loss $\times2/4$. Phải nhân với số GPU (ở đây là 2) vì DDP sẽ tự chia gradient cho 2. Kiểm tra: GPU 0 có gradient $6\times2/4=3$, GPU 1 có $10\times2/4=5$, trung bình là $4$. Quên nhân thì ra $2$.

    Cách hai: bỏ bớt hoặc lặp lại mẫu để các GPU có số mẫu bằng nhau.

2. **(Trung bình)** Sửa bản tự viết ở mục 2 để mỗi tham số được gửi ngay khi gradient của nó xong. Gợi ý: `p.register_post_accumulate_grad_hook`.

??? success "Lời giải"
    Gắn hook gọi `dist.all_reduce(p.grad, async_op=True)` và cất lại đối tượng trả về. Sau `backward()`, gọi `.wait()` cho từng cái rồi chia cho `world`. Đây là DDP không có bucket. Gửi hàng trăm tensor nhỏ riêng lẻ chậm hơn gửi vài nhóm lớn, nên bản thật mới gom lại.

3. **(Khó)** All-reduce kiểu vòng với $N$ GPU và gradient cỡ $S$. Tính lượng dữ liệu mỗi GPU phải gửi. So với cách để một GPU thu hết rồi phát lại.

??? success "Lời giải"
    Chia gradient thành $N$ mảnh, mỗi mảnh cỡ $S/N$. Giai đoạn một có $N-1$ bước. Ở mỗi bước, mỗi GPU gửi một mảnh cho GPU kế bên, và GPU nhận cộng mảnh đó vào mảnh cùng vị trí của mình. Xong giai đoạn này, mỗi GPU giữ tổng hoàn chỉnh của đúng một mảnh. Giai đoạn hai thêm $N-1$ bước nữa để chuyền các mảnh đã cộng đi khắp vòng. Vậy mỗi GPU gửi $2(N-1)$ mảnh, tức $2(N-1)S/N<2S$. Cách kia: GPU trung tâm phải nhận $(N-1)S$ và phát $(N-1)S$, tăng theo số GPU và thành chỗ nghẽn.
