from collections import defaultdict
from typing import Iterable, Dict, List, Any, Optional, Union, Type

import os
import torch
import torch.nn as nn
import torch.distributed as dist

from src import dist_utils
from src.common_utils import to, maybe_first_element
from src.model_utils import InputCollector, ForwardInterrupt, LINEAR_LAYERS, select_layers
from src.quant_utils_gptq import GPTQLinear
from src.quant_utils_matgpqt import FakeMatryoshkaLinear
from src.mat_gptq import MatGPTQ
from src.gptq import GPTQ

class Quantizer:

    def __init__(
        self,
        model: nn.Module,
        data_loader: Iterable,
        quantizable_modules: str,
        pre_block_modules: List[str],
        save_dir: Union[str, os.PathLike],
        block_modules: str,
        quant_method: Type[MatGPTQ] | Type[GPTQ],
        quant_kwargs: Dict[str, Any] = {},
        device: Optional[torch.device] = None,
        cpu_offload_modules: bool = False,
        cpu_offload_activations: bool = False,
        num_gpu_layers: Optional[int] = None,
        share_gate_up_hessian: bool = True,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.data_loader = data_loader
        self.quantizable_modules = quantizable_modules
        self.pre_block_modules = pre_block_modules
        self.block_modules = block_modules
        self.save_dir = save_dir
        self.quant_method = quant_method
        self.quant_kwargs = quant_kwargs
        self.device = device
        self.cpu_offload_modules = cpu_offload_modules
        self.cpu_offload_activations = cpu_offload_activations
        # 控制同时常驻 GPU 的 Transformer 层数：
        #   - None: 沿用旧行为（cpu_offload_modules=True 时常驻 1 层，否则全驻留）
        #   - <= 0 (如 -1): 所有层全部常驻 GPU（大显存直接填满）
        #   - K >= 1: 滑动窗口同时常驻 K 层在 GPU，算完一层换出一层并预搬入后面一层
        self.num_gpu_layers = num_gpu_layers
        # SwiGLU 中同一 expert 的 gate_proj 和 up_proj 输入完全相同，共享 Hessian 可省近一半显存
        self.share_gate_up_hessian = share_gate_up_hessian
        self.verbose = verbose

    @torch.no_grad()
    def quantize(self):
        device = self.device or next(self.model.parameters()).device
        # prepare pre blocks modules
        blocks = self._get_submodule(self.block_modules)
        num_blocks = len(blocks)
        pre_blocks = [self._get_submodule(module_name) for module_name in self.pre_block_modules]

        # 计算实际常驻 GPU 的层数 resident_k ∈ [1, num_blocks]
        if self.num_gpu_layers is None:
            resident_k = 1 if self.cpu_offload_modules else num_blocks
        elif self.num_gpu_layers <= 0 or self.num_gpu_layers >= num_blocks:
            resident_k = num_blocks
        else:
            resident_k = self.num_gpu_layers
        use_layer_offload = resident_k < num_blocks

        if self.verbose:
            dist_utils.print_on_main(
                f"[Quantizer] Total blocks: {num_blocks} | Resident GPU layers: {resident_k} "
                f"({'sliding-window offload' if use_layer_offload else 'all resident on GPU'})"
            )

        blocks[0] = blocks[0].to(device)
        for module in pre_blocks:
            module.to(device)
        # Cache
        if hasattr(self.model.config, "use_cache"):
            use_cache = self.model.config.use_cache
            self.model.config.use_cache = False
        # Input preparation #
        blocks[0] = InputCollector(blocks[0], cpu_offload=self.cpu_offload_activations)
        # TODO make namedtuple
        for inp_args, inp_kwargs in self.data_loader:
            try:
                self.model(*to(inp_args, device=device), **to(inp_kwargs, device=device))
            except ForwardInterrupt:
                pass
        input_args = blocks[0].input_args
        input_kwargs = blocks[0].input_kwargs
        blocks[0] = blocks[0].module

        if dist_utils.is_dist_available_and_initialized():
            dist.barrier()

        # 若开启 layer offload，先卸掉 embedding 等前置模块，给常驻 Transformer 层腾显存
        if use_layer_offload:
            for module in pre_blocks:
                module.cpu()

        # 预热常驻窗口：一次性把前 resident_k 层搬进 GPU（大显卡尽量填满）
        for preload_id in range(1, resident_k):
            blocks[preload_id] = blocks[preload_id].to(device)

        # Block quantization #
        for block_id, block in enumerate(blocks):
            if self.verbose:
                win_start = min(block_id, num_blocks - resident_k)
                win_end = win_start + resident_k - 1
                dist_utils.print_on_main(
                    f"Processing {self.block_modules} {block_id}/{num_blocks} "
                    f"(GPU resident layers: [{win_start}, {win_end}])."
                )
            block = block.to(device)
            # get layer prefix to select layers only within the block
            layer_prefix = f"{self.block_modules}.{block_id}."
            layers = select_layers(self.model, layer_prefix, self.quantizable_modules, LINEAR_LAYERS)

            # 若本层没有匹配到需要量化的子层（例如 DeepSeek-V2 的第 0 层是 dense 层），直接透传激活
            if len(layers) > 0:
                handles, hooks, shared_up_map = self._prepare_hooks_and_handles(layers)

                for inp_args, inp_kwargs in zip(input_args, input_kwargs):
                    out = block(*to(inp_args, device=device), **to(inp_kwargs, device=device))

                for _, h in hooks.items():
                    h.remove()

                if dist_utils.is_dist_available_and_initialized():
                    dist.barrier()

                self._quant_group(handles, shared_up_map)

                del handles
                del hooks

            # 用（可能已量化的）当前层前向生成下一层的输入激活
            for inp_args, inp_kwargs in zip(input_args, input_kwargs):
                out = block(*to(inp_args, device=device), **to(inp_kwargs, device=device))
                out = maybe_first_element(out)
                if self.cpu_offload_activations:
                    out = out.cpu()
                # change only first input argument
                if len(inp_args) > 0:
                    inp_args[0].data = out.to(inp_args[0].device)
                elif "hidden_states" in inp_kwargs:
                    inp_kwargs["hidden_states"] = out.to(inp_kwargs["hidden_states"].device)
                else:
                    raise ValueError("Unsupported block input format.")

            # 滑动窗口 offload：当前层算完后，仅当后面还有未搬进 GPU 的层时，才把当前层换出到 CPU 并搬入下一层
            if use_layer_offload:
                next_to_load = block_id + resident_k
                if next_to_load < num_blocks:
                    blocks[block_id] = block.cpu()
                    torch.cuda.empty_cache()
                    blocks[next_to_load] = blocks[next_to_load].to(device)
                elif block_id == num_blocks - 1:
                    # 全部结束后也清理显存碎片
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()

        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = use_cache

    def _get_submodule(self, module_name: str):
        return self.model.get_submodule(module_name)

    def _prepare_hooks_and_handles(self, layers: Dict[str, nn.Module]):
        handles = {}
        hooks = {}
        shared_up_map: Dict[str, str] = {}

        # 若启用 gate/up 共享 Hessian，找出成对的 (gate_proj -> up_proj) 或 Mixtral 的 (w1 -> w3)，跳过重复 hook
        if self.share_gate_up_hessian:
            for layer_name in layers:
                for src_suffix, dst_suffix in ((".gate_proj", "up_proj"), (".w1", "w3")):
                    if layer_name.endswith(src_suffix):
                        up_name = layer_name[: -len(src_suffix) + 1] + dst_suffix
                        if up_name in layers:
                            shared_up_map[layer_name] = up_name
        shared_up_targets = set(shared_up_map.values())

        for layer_name, layer in layers.items():
            handles[layer_name] = self._create_handle(layer)
            if layer_name in shared_up_targets:
                continue

            def update_handle_hook(name):
                def _hook(_, inp, out):
                    handles[name].update(inp[0])

                return _hook

            hooks[layer_name] = layer.register_forward_hook(update_handle_hook(layer_name))
        return handles, hooks, shared_up_map

    def _create_handle(self, layer):
        QUANT_METHOD = self.quant_method
        return QUANT_METHOD(layer, **self.quant_kwargs)

    def _quant_group_gptq(self, handle_name: str, handle: GPTQ):
        qweight, scales, zeros, perm = handle.quantize()
        qlayer = GPTQLinear(
            qweight,
            scales,
            zeros,
            bias=handle.layer.bias,
            perm=perm,
            bits=8 if handle.bitwidth > 4 else 4,
        )

        dequantized_weight = qlayer.get_weight()
        if dist_utils.is_main():
            os.makedirs(os.path.join(self.save_dir, handle_name), exist_ok=True)
            # Map tensor to CPU before save
            if perm is not None:
                invperm = torch.argsort(perm)
                torch.save(dequantized_weight[:, invperm].cpu(), os.path.join(self.save_dir, handle_name, f"{int(handle.bitwidth)}.pt"))
            else:
                torch.save(dequantized_weight.cpu(), os.path.join(self.save_dir, handle_name, f"{int(handle.bitwidth)}.pt"))

        return qlayer

    def _quant_group_mat_gptq(self, handle_name: str, handle: MatGPTQ):
        qweight, scales, zeros, perm = handle.quantize()
        qlayer = FakeMatryoshkaLinear(
            qweight,
            scales,
            zeros,
            bias=handle.layer.bias,
            perm=perm,
            master_bitwidth=handle.master_bitwidth,
            slice_bitwidth=handle.master_bitwidth,
        )

        if dist_utils.is_main():
            os.makedirs(os.path.join(self.save_dir, handle_name), exist_ok=True)
            # Map tensor to CPU before save
            torch.save(
                {
                    "qweight": qweight.cpu(),
                    "scale": scales.cpu(),
                    "zero": zeros.cpu(),
                    "perm": perm.cpu() if perm is not None else None,
                },
                os.path.join(self.save_dir, handle_name, "data.pt"),
            )
        return qlayer

    def _quant_and_replace_one(self, handle_name: str, handle: Union[MatGPTQ, GPTQ]):
        if self.verbose:
            dist_utils.print_on_main(f"Quantizing {handle_name}")
        if isinstance(handle, GPTQ):
            qlayer = self._quant_group_gptq(handle_name, handle)
        elif isinstance(handle, MatGPTQ):
            qlayer = self._quant_group_mat_gptq(handle_name, handle)
        else:
            raise TypeError(f"Unsupported quantization handle: {type(handle)}")

        # Replace original layer by quantized layer with given bitwidth
        parent_name, child_name = handle_name.rsplit(".", 1)
        parent_module = self.model.get_submodule(parent_name)
        setattr(parent_module, child_name, qlayer)
        handle.reset()

    def _quant_group(self, handles: Dict[str, Union[MatGPTQ, GPTQ]], shared_up_map: Optional[Dict[str, str]] = None):
        shared_up_map = shared_up_map or {}
        shared_up_targets = set(shared_up_map.values())

        for handle_name, handle in handles.items():
            # 与 gate_proj 共享 Hessian 的 up_proj 会紧跟在 gate_proj 处一起量化，这里跳过避免重复处理
            if handle_name in shared_up_targets:
                continue

            up_name = shared_up_map.get(handle_name)
            if up_name is not None:
                # 在 gate_proj.quantize() 原地加阻尼前，先只为当前这 1 个 expert 克隆一份 Hessian 给 up_proj
                up_handle = handles[up_name]
                if handle.H is not None:
                    up_handle.H = handle.H.clone()
                self._quant_and_replace_one(handle_name, handle)
                self._quant_and_replace_one(up_name, up_handle)
            else:
                self._quant_and_replace_one(handle_name, handle)
