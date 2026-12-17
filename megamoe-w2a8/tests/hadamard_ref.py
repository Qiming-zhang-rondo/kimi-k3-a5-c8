"""CPU reference for blockwise normalized H64 before input MX quantization."""
import torch


def hadamard64(x):
    """Apply H64/8 along the last dimension, rounding only the result to x.dtype."""
    if x.device.type != 'cpu' or x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError('expected a CPU BF16 or FP32 tensor')
    if not x.ndim or not x.size(-1) or x.size(-1) % 64:
        raise ValueError('expected a positive multiple of 64 in the last dimension')
    y = x.float()
    for stride in (1, 2, 4, 8, 16, 32):
        a, b = y.unflatten(-1, (x.size(-1) // (2 * stride), 2, stride)).unbind(-2)
        y = torch.cat((a + b, a - b), dim=-1).flatten(-2)
    return (y * 0.125).to(x.dtype)
