from typing import Tuple, Optional, List

import torch
import torch.nn as nn
import torch.distributed as dist
from torch import Tensor
from torch.nn.modules.conv import _ConvNd

from src import dist_utils
from src import model_utils
from src import linalg_utils as linalg_utils
from src.quant_utils_matgpqt import MatryoshkaQuantizer, get_matryoshka_lut


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class MatGPTQ:

    def __init__(
        self,
        layer: nn.Module,
        bitwidth_options: List[int],
        bitwidth_weights: List[float],
        perchannel: bool = True,
        group_size: Optional[int] = None,
        sym: bool = False,
        rel_damp: float = 1e-2,
        block_size: int = None,
        act_order: bool = False,
        verbose: bool = False,
    ):
        assert max(bitwidth_options) <= 8, "Master bitwidth cannot exceed 8 bits."
        self._validate_layer(layer)
        self.layer = layer
        self.W = self.layer.weight
        self.d_row, self.d_col = model_utils.get_number_of_rows_and_cols(layer)
        # MatGPTQ hyperparameters
        self.master_bitwidth = max(bitwidth_options)
        self.bitwidth_options = bitwidth_options
        # 底层 quant_utils_matgpqt.quantize 按 dict 查询每个位宽的权重；若传入 list 则自动转 dict
        if isinstance(bitwidth_weights, dict):
            self.bitwidth_weights = bitwidth_weights
        else:
            self.bitwidth_weights = {b: w for b, w in zip(bitwidth_options, bitwidth_weights)}
        self.rel_damp = rel_damp
        self.block_size = block_size or self.d_col
        self.act_order = act_order
        self.group_size = group_size
        # Quantizer hyperparameters
        self.quantizer = MatryoshkaQuantizer()
        self.quantizer.configure(bits=self.master_bitwidth, perchannel=perchannel, sym=sym)
        # backup layer properties
        self.W_device = self.W.device
        self.W_dtype = self.W.dtype
        self.W_shape = self.W.shape
        # init hessian
        self.H = None
        self.num_samples = 0
        # misc args
        self.verbose = verbose

    @staticmethod
    def _validate_layer(layer):
        assert isinstance(
            layer, (nn.Linear, _ConvNd)
        ), "OBC supports only linear and convolutional layers."

    # preparatory methods
    @torch.no_grad()
    def update(self, input: Tensor) -> None:
        """
        Update the estimate of Hessian matrix from a batch of data.

        Args:
            input: batch of layer inputs
        """
        # MoE 路由下，某些 expert 在当前 batch 可能分到 0 个 token；直接跳过避免 0/(0+0) 除零
        if input is None or input.numel() == 0:
            return
        # get batch size
        batch_size = input.shape[0]
        # init hessian
        if self.H is None:
            self.H = torch.zeros(
                (self.d_col, self.d_col), device=input.device, dtype=torch.float32
            )
        # input reshaping
        if isinstance(self.layer, nn.Linear):
            input = input.reshape(-1, input.shape[-1])
        else:
            unfold = nn.Unfold(
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=self.layer.padding,
                stride=self.layer.stride,
            )
            # output size (batch_size, channels * \prod kernel_size, num_patches)
            input = unfold(input)
            input = input.transpose(1, 2).flatten(0, 1)
        # cast input to float32 before addition
        input = input.float()
        # hessian update
        beta = self.num_samples / (self.num_samples + batch_size)
        alpha = 2.0 / (self.num_samples + batch_size)
        self.H.addmm_(input.T, input, beta=beta, alpha=alpha)
        # update number of collected samples
        self.num_samples += batch_size

    def reset(self) -> None:
        self.W = self.layer.weight
        self.H = None
        self.num_samples = 0
        torch.cuda.empty_cache()

    @torch.no_grad()
    def quantization_pre_step(self) -> None:
        """
        Preparatory step with hessian regularization and weight reshaping.
        """
        # 刷新当前权重所在设备（配合 layer offload 在 CPU/GPU 间搬运）
        self.W_device = self.W.device

        # 1) Hessian preparation
        # MoE 场景下冷门 expert 可能在当前 rank 收到 0 个 token：
        # 先补全零矩阵再做跨卡 all_reduce（避免多卡死锁，也不污染其他 rank 的有效 Hessian）
        if self.H is None:
            self.H = torch.zeros((self.d_col, self.d_col), device=self.W_device, dtype=torch.float32)
        elif self.H.device != self.W_device:
            self.H = self.H.to(self.W_device)
        # synchronize Hessians
        if dist_utils.is_dist_available_and_initialized():
            dist.all_reduce(self.H, op=dist.ReduceOp.AVG)
        # 若所有 rank 合计依然 0 命中，则用单位阵 I 兜底（数学上等价于无 Hessian 的 Matryoshka RTN）
        if torch.diag(self.H).sum() == 0:
            if self.verbose:
                dist_utils.print_on_main("[MatGPTQ] Cold expert received 0 calibration tokens; falling back to identity Hessian (RTN).")
            self.H = torch.eye(self.d_col, device=self.W_device, dtype=torch.float32)
        # get ids of pruned channels
        pruned_ids = torch.diag(self.H) == 0
        self.H[pruned_ids, pruned_ids] = 1
        # Hessian regularization
        damp = self.rel_damp * torch.diag(self.H).mean()
        self.H[range(self.d_col), range(self.d_col)] += damp
        # 2) Weight preparation
        # copy weight, flatten and convert to float
        self.W = self.W.clone().float()
        if isinstance(self.layer, _ConvNd):
            self.W = self.W.flatten(1, -1)
        self.W[:, pruned_ids] = 0
        # flag pre step as completed
        self.pre_step_completed = True

    @torch.no_grad()
    def step(self) -> Tuple[dict, dict, dict, Optional[Tensor]]:
        # 1) define constants and chunk
        d_row, d_col, block_size, device, dtype = (
            self.d_row,
            self.d_col,
            self.block_size,
            self.W_device,
            self.W_dtype,
        )
        # get quantization group size
        group_size = self.group_size or d_col
        num_groups = d_col // group_size

        qweight = torch.empty(d_row, d_col, device=device, dtype=torch.uint8)
        scale = torch.empty(d_row, num_groups, device=device, dtype=dtype)
        zero = torch.empty(d_row, num_groups, device=device, dtype=dtype)

        perm = None
        if self.act_order:
            perm = torch.argsort(torch.diag(self.H), descending=True)
            self.W.data = self.W[:, perm]
            self.H.data = self.H[perm, :][:, perm]

        if dist_utils.is_main():
            # prepare weight and Cholesky of H^{-1}
            w_all, H_inv_cho_all = self._prepare()

            w = w_all.clone()
            H_inv_cho = H_inv_cho_all.clone()

            quantizer = self.quantizer
            if not quantizer.ready():
                quantizer.find_params(w, weight=True)

            if not self.group_size:
                self.scale = quantizer.scale.to(dtype)
                self.zero = quantizer.zero.to(zero.dtype)

            # iterate over columns
            for c1 in range(0, d_col, block_size):
                c2 = min(c1 + block_size, d_col)
                ncols = c2 - c1  # number of columns
                w_blk = w[:, c1:c2].clone()  # column-wise weight slice
                errs = torch.zeros_like(w_blk)
                losses_blk = torch.zeros_like(w_blk)
                H_inv_cho_blk = H_inv_cho[c1:c2, c1:c2]
                # 2) iterate over block
                for i in range(ncols):
                    w_ci = w_blk[:, i]
                    d = H_inv_cho_blk[i, i]

                    if self.group_size and (c1 + i) % group_size == 0:
                        quantizer.find_params(
                            w[:, (c1 + i) : (c1 + i + group_size)], weight=True
                        )
                        scale[:, (c1 + i) // group_size] = quantizer.scale.flatten()
                        zero[:, (c1 + i) // group_size] = quantizer.zero.flatten()

                    q, loss = quantizer.quantize(
                        w_ci.unsqueeze(1), self.bitwidth_options, self.bitwidth_weights
                    )
                    err = loss.flatten()
                    qweight[:, c1 + i] = q.flatten()
                    err = (err / len(self.bitwidth_options)) / d
                    losses_blk[:, i] = err**2

                    w[:, c1 + i] = quantizer.dequantize(q, self.master_bitwidth, self.master_bitwidth).flatten()
                    w_blk[:, i:].addr_(err, H_inv_cho_blk[i, i:], alpha=-1)
                    errs[:, i] = err
                # 3) update the weights after block
                w[:, c2:].addmm_(errs, H_inv_cho[c1:c2, c2:], alpha=-1)
        else:
            qweight = torch.empty(d_row, d_col, device=device, dtype=torch.uint8)
            scale = torch.empty(d_row, num_groups, device=device, dtype=dtype)
            zero = torch.empty(d_row, num_groups, device=device, dtype=dtype)

        if dist_utils.is_dist_available_and_initialized():
            dist.barrier()
            dist.broadcast(qweight, src=0)
            dist.broadcast(scale, src=0)
            dist.broadcast(zero, src=0)

        return qweight, scale, zero, perm

    def quantize(self) -> Tensor:
        self.quantization_pre_step()
        return self.step()

    @classmethod
    @torch.no_grad()
    def quantize_batch(cls, handles: List["MatGPTQ"]) -> List[Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]]:
        """
        对一组同形状的 MatGPTQ 句柄（如 MoE 单层内多个同维度 expert）做数学完全等价的批量量化：
        将原本逐 expert 串行发射的 ~35 万次小 kernel 合并成 [B, d_row, d_col] 批量运算，提速百倍以上。
        """
        ref = handles[0]
        if len(handles) <= 1 or ref.act_order or not ref.quantizer.perchannel:
            return [h.quantize() for h in handles]

        # 1) 所有 rank 按相同顺序完成 pre_step（含多卡 Hessian all_reduce 与冷门 expert 单位阵兜底）
        for h in handles:
            h.quantization_pre_step()

        B = len(handles)
        d_row, d_col, block_size, device, dtype = (
            ref.d_row,
            ref.d_col,
            ref.block_size,
            ref.W_device,
            ref.W_dtype,
        )
        group_size = ref.group_size or d_col
        num_groups = d_col // group_size
        sym = ref.quantizer.sym
        maxq_val = int(ref.quantizer.maxq.item())
        maxq_f = float(maxq_val)

        qweight = torch.empty((B, d_row, d_col), device=device, dtype=torch.uint8)
        scale = torch.empty((B, d_row, num_groups), device=device, dtype=dtype)
        zero = torch.empty((B, d_row, num_groups), device=device, dtype=dtype)

        if dist_utils.is_main():
            w_list, h_inv_cho_list = [], []
            for h in handles:
                wi, hi = h._prepare()
                w_list.append(wi)
                h_inv_cho_list.append(hi)
            w = torch.stack(w_list, dim=0)                      # [B, d_row, d_col], fp32
            H_inv_cho = torch.stack(h_inv_cho_list, dim=0)      # [B, d_col, d_col], fp32
            del w_list, h_inv_cho_list

            thresholds, opt_q, s_sum, num_bits = get_matryoshka_lut(
                maxq_val, ref.bitwidth_options, ref.bitwidth_weights, device
            )

            def _find_params_batch(w_slice: Tensor):
                xmin = w_slice.amin(dim=-1)
                xmax = w_slice.amax(dim=-1)
                if sym:
                    xmax = torch.maximum(xmin.abs(), xmax)
                    xmin = torch.where(xmin < 0, -xmax, xmin)
                eq = xmin == xmax
                xmin = torch.where(eq, -1.0, xmin)
                xmax = torch.where(eq, 1.0, xmax)
                sc = (xmax - xmin) / maxq_f
                zp = torch.full_like(sc, (maxq_f + 1.0) / 2.0) if sym else torch.round(-xmin / sc)
                return sc, zp

            if not ref.group_size:
                scale_g, zero_g = _find_params_batch(w)
                scale[:, :, 0] = scale_g
                zero[:, :, 0] = zero_g

            # 2) 按 block_size 逐块推进，与单层 step() 的列更新及误差补偿公式完全一致
            for c1 in range(0, d_col, block_size):
                c2 = min(c1 + block_size, d_col)
                ncols = c2 - c1
                w_blk = w[:, :, c1:c2].clone()
                errs = torch.empty_like(w_blk)
                H_inv_cho_blk = H_inv_cho[:, c1:c2, c1:c2]

                for i in range(ncols):
                    if ref.group_size and (c1 + i) % group_size == 0:
                        scale_g, zero_g = _find_params_batch(w[:, :, (c1 + i) : (c1 + i + group_size)])
                        scale[:, :, (c1 + i) // group_size] = scale_g
                        zero[:, :, (c1 + i) // group_size] = zero_g

                    w_ci = w_blk[:, :, i]                                       # [B, d_row]
                    v = w_ci / scale_g + zero_g
                    q = opt_q[torch.bucketize(v, thresholds)]                   # [B, d_row], uint8
                    qweight[:, :, c1 + i] = q
                    loss = num_bits * w_ci - scale_g * (s_sum[q.long()] - num_bits * zero_g)
                    d = H_inv_cho_blk[:, i, i].unsqueeze(1)                     # [B, 1]
                    err = (loss / num_bits) / d
                    errs[:, :, i] = err
                    w_blk[:, :, i:].baddbmm_(err.unsqueeze(2), H_inv_cho_blk[:, i : i + 1, i:], alpha=-1.0)

                if c2 < d_col:
                    w[:, :, c2:].baddbmm_(errs, H_inv_cho[:, c1:c2, c2:], alpha=-1.0)

        if dist_utils.is_dist_available_and_initialized():
            dist.barrier()
            dist.broadcast(qweight, src=0)
            dist.broadcast(scale, src=0)
            dist.broadcast(zero, src=0)

        return [(qweight[b].clone(), scale[b].clone(), zero[b].clone(), None) for b in range(B)]

    @torch.no_grad()
    def _prepare(self):
        w = self.W
        # get columns with all zeros
        zero_cols = torch.nonzero(w.eq(0).all(dim=0))
        H = self.H
        # mask rows with zero input channels
        H[zero_cols, :] = 0
        H[:, zero_cols] = 0
        H[zero_cols, zero_cols] = 1
        # invert
        H = linalg_utils.inv_sym(H)
        H_inv_cho = torch.linalg.cholesky(H, upper=True)
        return w, H_inv_cho
