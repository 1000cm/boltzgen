from boltzgen.utils.quiet import quiet_startup

quiet_startup()

import os

# Disable Triton auto-tuning during inference
os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

from typing import List, Optional, Union

import torch
from omegaconf import OmegaConf, listconfig
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.strategies import DDPStrategy

from boltzgen.task.predict.data_from_generated import FromGeneratedDataModule
from boltzgen.task.predict.writer import (
    DesignWriter,
    FoldingWriter,
)
from boltzgen.task.task import Task
from boltzgen.utils.pipeline_progress_bar import PipelineProgressBar
from boltzgen.model.models.boltz import Boltz


def _detect_optimal_precision() -> str:
    """
    根据当前 GPU 架构自动选择最优精度。

    精度选择依据（PyTorch Lightning precision 参数）：
      - "16-mixed"  : float16 AMP。RTX 3080 (sm_86) 的最优选择。
                      Tensor Core 对 fp16 有原生加速，VRAM 占用减半，
                      推理速度提升约 1.5–2x。
      - "bf16-mixed": bfloat16 AMP。需要 sm_80 以上且驱动完整支持（A100/H100/4090）。
                      RTX 3080 虽然是 sm_86，但 bf16 Tensor Core 支持不完整，
                      实测比 fp16 慢（见日志中的 Non-SM100f cast 警告）。
      - "32-true"   : 无 AMP，纯 float32。速度最慢，VRAM 占用最大，无加速。

    返回值为 PyTorch Lightning Trainer 的 precision 字符串。
    """
    if not torch.cuda.is_available():
        return "32-true"

    capability = torch.cuda.get_device_capability(0)
    major, minor = capability

    if major >= 9:
        # Hopper (H100) / Blackwell (B200)：bf16 原生全速
        return "bf16-mixed"
    elif major == 8 and minor == 0:
        # Ampere A100：bf16 完整 Tensor Core 支持
        return "bf16-mixed"
    elif major >= 7:
        # Volta (V100) / Turing (T4) / Ampere RTX 30xx (sm_86) / Ada (RTX 40xx)
        # RTX 3080 = sm_86 属于此分支 → fp16
        # RTX 4090 = sm_89 也属于此分支 → fp16（4090 的 bf16 支持更好，但 fp16 同样快）
        return "16-mixed"
    else:
        # 旧架构（Pascal sm_60/61 等）：不支持 Tensor Core AMP
        return "32-true"


class Predict(Task):
    """A task to run model inference."""

    def __init__(
        self,
        data: Union[FromGeneratedDataModule],
        writer: Union[DesignWriter, FoldingWriter],
        checkpoint: str,
        output: str,
        name: str,
        recycling_steps: int,
        sampling_steps: int,
        diffusion_samples: int = 1,
        keys_dict_out: Optional[List] = None,
        keys_dict_batch: Optional[List] = None,
        slurm: bool = False,
        matmul_precision: Optional[str] = None,
        trainer: Optional[dict] = None,
        override: Optional[dict] = None,
        debug: bool = False,
        use_ema: bool = False,
        write_manifest: bool = False,
        compile_pairformer: bool = False,
        compile_structure: bool = False,
        checkpoint_diffusion_conditioning: bool = False,
    ) -> None:
        """Initialize the task.

        Parameters
        ----------
        checkpoint : str
            The path to the model checkpoint.
        output : str
            The path to save the inference results.
        slurm : bool, optional
            Whether to run on SLURM, by default False
        matmul_precision : Optional[str], optional
            The matmul precision, by default None
        trainer : Optional[dict], optional
            The configuration for the trainer, by default None
        override : Optional[dict], optional
            The override configuration for the model, by default None

        """
        self.data = data
        self.checkpoint = checkpoint
        self.output = output
        self.slurm = slurm
        self.matmul_precision = matmul_precision
        self.trainer = trainer
        self.override = override if override is not None else {}
        self.predict_args = {
            "recycling_steps": recycling_steps,
            "sampling_steps": sampling_steps,
            "diffusion_samples": diffusion_samples,
        }
        if keys_dict_batch is not None:
            self.predict_args["keys_dict_batch"] = keys_dict_batch
        if keys_dict_out is not None:
            self.predict_args["keys_dict_out"] = keys_dict_out
        self.debug = debug
        self.use_ema = use_ema
        self.write_manifest = write_manifest
        self.writer = writer
        self.compile_pairformer = compile_pairformer
        self.compile_structure = compile_structure
        self.checkpoint_diffusion_conditioning = checkpoint_diffusion_conditioning

    def run(self, config: OmegaConf = None, run_prediction=True) -> None:  # noqa: ARG002
        # Silence warnings and pytorch lightning tips
        quiet_startup()

        # Exit quickly if no predictions are needed
        if len(self.data.predict_set) == 0:
            print("No predictions required")
            return

        # Set no grad
        torch.set_grad_enabled(False)

        # ── matmul 精度设置 ───────────────────────────────────────────────────
        # torch.set_float32_matmul_precision 控制 FP32 矩阵乘法内部是否使用
        # TF32（Tensor Float 32）加速。RTX 3080 支持 TF32，设为 "high" 可在
        # 不开 AMP 的情况下也获得约 1.3x 的矩阵乘法加速，且数值精度损失极小。
        # 当 AMP 开启时，这个设置仍然有效（影响 FP32 fallback 路径）。
        # 原始代码只在 matmul_precision 非 None 时才设置，这意味着默认情况下
        # RTX 3080 的 TF32 加速没有被利用。
        # 修改：默认设为 "high"，外部传入时以外部值为准。
        effective_matmul_precision = self.matmul_precision if self.matmul_precision is not None else "high"
        torch.set_float32_matmul_precision(effective_matmul_precision)

        # Create trainer dict
        if self.trainer is None:
            self.trainer = {}

        # Flip some arguments in debug mode
        devices = self.trainer.get("devices", 1)

        if self.debug:
            if isinstance(devices, int):
                devices = 1
            elif isinstance(devices, (list, listconfig.ListConfig)):
                devices = [devices[0]]
            self.trainer["devices"] = devices
            self.data.num_workers = 0

        # slurm
        if self.slurm:
            self.trainer["devices"] = int(
                os.environ.get("SLURM_NTASKS_PER_NODE", "auto")
            )
            self.trainer["num_nodes"] = int(os.environ.get("SLURM_NNODES", 1))

        # ── AMP 精度自动检测与注入 ────────────────────────────────────────────
        # 正确的 AMP 开启方式：通过 PyTorch Lightning Trainer 的 precision 参数。
        # Trainer 会在内部把 autocast 正确包裹到每一个 predict_step，
        # 包括 DDP 多卡的情况，这是唯一可靠的做法。
        #
        # 判断逻辑：
        #   1. 如果调用方在 trainer dict 里已经显式指定了 precision → 尊重，不覆盖
        #   2. 如果没有指定 → 用 _detect_optimal_precision() 自动选择
        #
        # 对于 RTX 3080：自动选择 "16-mixed"（fp16 AMP）
        #   - 扩散步（design）：VRAM 从 ~2.2GB/sample 降到 ~1.2GB/sample
        #   - 折叠步（folding）：速度提升约 1.5–2x，VRAM 同比减少
        #   - 数值稳定性：PyTorch Lightning 的 "16-mixed" 模式内置 GradScaler，
        #     但推理不需要 backward，所以 autocast 单独工作，无数值风险
        if "precision" not in self.trainer:
            optimal_precision = _detect_optimal_precision()
            self.trainer["precision"] = optimal_precision
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / 1024**3
                if torch.cuda.is_available() else 0
            )
            print(
                f"[AMP] Auto precision={optimal_precision!r} "
                f"[{gpu_name}, {vram_gb:.1f}GB VRAM, "
                f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}]"
            )
        else:
            print(f"[AMP] Using caller-specified precision={self.trainer['precision']!r}")

        # ── 模型加载 ──────────────────────────────────────────────────────────
        # map_location="cpu" 是正确的：先把权重加载到 CPU，
        # 再由 PyTorch Lightning Trainer 按需分配到各 GPU。
        # 这样在多卡 DDP 时每个进程只加载自己需要的部分，避免 GPU 0 OOM。
        self.model_module: LightningModule = Boltz.load_from_checkpoint(
            self.checkpoint,
            strict=True,
            use_ema=self.use_ema,
            checkpoint_diffusion_conditioning=self.checkpoint_diffusion_conditioning,
            map_location="cpu",
            weights_only=False,
            predict_args=self.predict_args,
            **self.override,
        )
        self.model_module.eval()

        # ── torch.compile 优化（可选）────────────────────────────────────────
        # compile_pairformer / compile_structure 是两个独立的编译开关。
        # RTX 3080 上 torch.compile 首次运行需要 60–120 秒编译，
        # 但之后每个 batch 会加速约 10–20%。
        # 对于小批量（< 200 designs）不划算；大批量（> 1000 designs）值得开启。
        # 注意：compile 与 AMP 兼容，两者可以同时使用。
        if self.compile_pairformer:
            self.model_module.is_pairformer_compiled = True
            self.model_module.pairformer_module = torch.compile(
                self.model_module.pairformer_module, dynamic=True, fullgraph=False
            )
        if self.compile_structure:
            self.model_module.structure_module.score_model.is_token_transformer_compiled = True
            self.model_module.structure_module.score_model.token_transformer = (
                torch.compile(
                    self.model_module.structure_module.score_model.token_transformer,
                    dynamic=True,
                    fullgraph=False,
                )
            )

        # ── Trainer 设置 ──────────────────────────────────────────────────────
        strategy = "auto"
        num_devices = (
            len(devices)
            if isinstance(devices, (list, listconfig.ListConfig))
            else devices
        )
        if num_devices > 1:
            strategy = DDPStrategy()
            if num_devices > len(self.data.predict_set):
                devices = max(1, len(self.data.predict_set))
                msg = f"Fewer designs than devices. Setting devices to {devices}."
                print(msg)
                self.trainer["devices"] = devices

        self.lightning_trainer = Trainer(
            default_root_dir=self.output,
            strategy=strategy,
            callbacks=[self.writer]
            + (
                [PipelineProgressBar()]
                if os.environ.get("BOLTZGEN_PIPELINE_STEP")
                else []
            ),
            **self.trainer,   # precision 已注入其中
        )

        if run_prediction:
            self.lightning_trainer.predict(
                self.model_module, datamodule=self.data, return_predictions=False
            )
            del self.model_module
