"""Checkpointing tối giản của bài B4: bỏ activation, tính lại khi backward."""

import torch


class Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run, x):
        ctx.run = run
        ctx.save_for_backward(x)
        with torch.no_grad():  # không ghi đồ thị, nên không giữ activation
            return run(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        x = x.detach().requires_grad_()
        with torch.enable_grad():  # chạy lại, lần này có ghi
            out = ctx.run(x)
        out.backward(grad)  # gradient của tham số cộng thẳng vào .grad
        return None, x.grad
