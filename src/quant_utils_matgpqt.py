import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


__all__ = ["FakeMatryoshkaLinear", "matryoshka_slice", "dequantize", "quantize", "get_matryoshka_lut"]

# 缓存不同 (maxq, bit_options, bit_weights, device) 对应的精确下包络查找表，避免逐列重复构建 256 路张量
_MATRYOSHKA_LUT_CACHE = {}


def matryoshka_slice(x: Tensor, master_bitwidth: int, slice_bitwidth: int):    
    drop = 8 - slice_bitwidth # always assume 8 bit store
    floor = x >> drop
    
    if master_bitwidth == slice_bitwidth:
        return torch.clamp(floor, 0, 2**slice_bitwidth - 1)
    
    round_bit = (x >> (drop - 1)) & 1
    return torch.clamp(floor + round_bit, 0, 2**slice_bitwidth - 1)

def dequantize(q, scale, zero, master_bitwidth, slice_bitwidth):
    q_slices = matryoshka_slice(q, master_bitwidth, slice_bitwidth)
    q_shifted = q_slices << (master_bitwidth - slice_bitwidth)
    return scale * (q_shifted - zero)


def get_matryoshka_lut(maxq: int, bit_options, bit_weights, device: torch.device):
    """
    将 argmin_{q in 0..maxq} sum_b w_b * (x - scale*(s_b(q) - zero))^2 精确等价化简为 1D 下包络查找表：
      令 v = x / scale + zero，误差关于 q 的部分为 C[q] - 2*A[q]*v（256 条直线取下包络），
      单次 torch.bucketize(v, thresholds) 即可 O(log 256) 求得完全等价的最优 q*，免去 [256, d_row] 广播。
    """
    maxq_int = int(maxq.item()) if isinstance(maxq, Tensor) else int(maxq)
    bit_opts_key = tuple(sorted(set(int(b) for b in bit_options)))
    weights_map = bit_weights or {}
    weights_key = tuple((b, float(weights_map.get(b, 1.0))) for b in bit_opts_key)
    cache_key = (maxq_int, bit_opts_key, weights_key, str(device))
    cached = _MATRYOSHKA_LUT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    master_bitwidth = max(bit_opts_key)
    qs = torch.arange(maxq_int + 1, dtype=torch.int64)
    s_mat = torch.stack(
        [matryoshka_slice(qs, master_bitwidth, b) << (master_bitwidth - b) for b in bit_opts_key],
        dim=0,
    ).to(torch.float64)                                                           # [K, maxq+1]
    w_vec = torch.tensor([w for _, w in weights_key], dtype=torch.float64).view(-1, 1)
    A = (w_vec * s_mat).sum(dim=0)                                                # [maxq+1]
    C = (w_vec * (s_mat ** 2)).sum(dim=0)                                         # [maxq+1]
    S_sum = s_mat.sum(dim=0)                                                      # [maxq+1]

    # 按斜率 -2*A[q] 递减（即 A[q] 递增）扫描，构建精确下包络的凸壳与切换阈值
    order = sorted(range(maxq_int + 1), key=lambda q: (A[q].item(), C[q].item(), q))
    hull_q, hull_t = [], []
    for q in order:
        aq, cq = A[q].item(), C[q].item()
        if hull_q and abs(aq - A[hull_q[-1]].item()) < 1e-12:
            continue
        while hull_q:
            p = hull_q[-1]
            ap, cp = A[p].item(), C[p].item()
            t = (cq - cp) / (2.0 * (aq - ap))
            if hull_t and t <= hull_t[-1]:
                hull_q.pop()
                hull_t.pop()
            else:
                hull_t.append(t)
                break
        hull_q.append(q)

    lut = (
        torch.tensor(hull_t, device=device, dtype=torch.float32),
        torch.tensor(hull_q, device=device, dtype=torch.uint8),
        S_sum.to(device=device, dtype=torch.float32),
        float(len(bit_opts_key)),
    )
    _MATRYOSHKA_LUT_CACHE[cache_key] = lut
    return lut


def quantize(x, scale, zero, maxq, bit_options, bit_weights):
    thresholds, opt_q, s_sum, num_bits = get_matryoshka_lut(maxq, bit_options, bit_weights, x.device)
    v = x / scale + zero
    qweight = opt_q[torch.bucketize(v, thresholds)]
    loss = num_bits * x - scale * (s_sum[qweight.long()] - num_bits * zero)
    return qweight, loss

class MatryoshkaQuantizer(nn.Module):
    def __init__(self, shape=1):
        super(MatryoshkaQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel=False,
        sym=True,
        norm=2.0,
        grid=100,
        maxshrink=0.8,
        reserved_bins: int = 0,
    ):
        self.bits = bits
        self.maxq = torch.tensor(2**bits - 1 - reserved_bins)
        self.perchannel = perchannel
        self.sym = sym
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink

    def find_params(self, x, weight=False):
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            if weight:
                x = x.flatten(1)
            else:
                if len(shape) == 4:
                    x = x.permute([1, 0, 2, 3])
                    x = x.flatten(1)
                if len(shape) == 3:
                    x = x.reshape((-1, shape[-1])).t()
                if len(shape) == 2:
                    x = x.t()
        else:
            x = x.flatten().unsqueeze(0)

        xmin = x.min(1).values
        xmax = x.max(1).values

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmin < 0
            if torch.any(tmp):
                xmin[tmp] = -xmax[tmp]
        tmp = xmin == xmax
        xmin[tmp] = -1
        xmax[tmp] = +1

        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)

        if not self.perchannel:
            if weight:
                tmp = shape[0]
            else:
                tmp = shape[1] if len(shape) != 3 else shape[2]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        if weight:
            shape = [-1] + [1] * (len(shape) - 1)
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            return
        if len(shape) == 4:
            self.scale = self.scale.reshape((1, -1, 1, 1))
            self.zero = self.zero.reshape((1, -1, 1, 1))
        if len(shape) == 3:
            self.scale = self.scale.reshape((1, 1, -1))
            self.zero = self.zero.reshape((1, 1, -1))
        if len(shape) == 2:
            self.scale = self.scale.unsqueeze(0)
            self.zero = self.zero.unsqueeze(0)

    def quantize(self, x, bitwidth_options, bitwidth_weights=None):
        if self.ready():
            return quantize(
                x, self.scale, self.zero, self.maxq, bitwidth_options, bitwidth_weights
            )
        return x

    def dequantize(self, x, master_bitwidth, slice_bitwidth):
        if self.ready():
            return dequantize(
                x, self.scale, self.zero, master_bitwidth, slice_bitwidth
            )
        return x

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


class FakeMatryoshkaLinear(nn.Module):

    def __init__(
        self, qweight, scale, zero, bias=None, perm=None, master_bitwidth=8, slice_bitwidth=8
    ) -> None:
        assert (
            slice_bitwidth <= master_bitwidth
        ), "slice_bits must be less than or equal to max_bits"
        super().__init__()
        self.master_bitwidth = master_bitwidth
        self.slice_bitwidth = slice_bitwidth
        self.in_features = qweight.shape[1]
        self.out_features = qweight.shape[0]
        self.perm = perm
        if perm is not None:
            self.invperm = perm.argsort()
        else:
            self.invperm = None

        self.register_buffer("qweight", qweight)
        self.scale = nn.Parameter(scale)
        self.register_buffer("zero", zero)

        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)

    def get_weight(self):
        qweight = self.qweight

        scale = self.scale.view(qweight.shape[0], -1, 1)
        zero = self.zero.view(qweight.shape[0], -1, 1)

        num_groups = scale.shape[1]
        weight = dequantize(
            qweight.view(qweight.shape[0], num_groups, -1),
            scale,
            zero,
            self.master_bitwidth,
            self.slice_bitwidth,
        ).view_as(qweight)
        return weight

    def forward(self, input: torch.Tensor):
        if self.perm is not None:
            input = input[..., self.perm]
        # get weight without outliers (cast to input.dtype so fp16/bf16 forward never mismatches)
        weight = self.get_weight().to(input.dtype)
        bias = self.bias.to(input.dtype) if self.bias is not None else None
        out = F.linear(input, weight, bias)
        return out
