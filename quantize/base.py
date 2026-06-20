import importlib.util
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from config import ModelConfig, QuantizationConfig, model_config, quant_config

log = logging.getLogger(__name__)

# FA2 available → use it; otherwise fall back to PyTorch's built-in memory-efficient SDPA
_has_fa2 = importlib.util.find_spec("flash_attn") is not None
ATTN_IMPL = "flash_attention_2" if _has_fa2 else "sdpa"


class BaseQuantizer(ABC):
    method: str = ""

    def __init__(self, cfg: ModelConfig = model_config, qcfg: QuantizationConfig = quant_config):
        self.cfg = cfg
        self.qcfg = qcfg
        self.output_dir = Path(cfg.output_base_dir) / f"{self._safe_model_name()}_{self.method}"

    def _safe_model_name(self) -> str:
        return self.cfg.model_id.replace("/", "--")

    def _ensure_output_dir(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def check_memory_preflight(self) -> bool:
        """
        Estimate peak GPU/CPU memory for this quantization pass and warn if tight.
        Attention activation saving from FA2/SDPA is already reflected.
        Returns True if resources look sufficient, False if OOM is likely.
        """
        try:
            import psutil
            import torch
        except ImportError:
            return True

        if not torch.cuda.is_available():
            log.warning("[PREFLIGHT] CUDA를 찾을 수 없어 메모리 점검을 건너뜁니다.")
            return True

        # Llama 3 8B: 16GB FP16 weights
        weight_gb = 16.1

        # Attention activation per forward pass (O(L²) without FA2, O(L) with)
        # 32 layers × 8 KV heads × head_dim=128 × 2 (K+V) × bytes_per_elem
        if ATTN_IMPL in ("flash_attention_2", "sdpa"):
            # FA2/SDPA: attention matrix never fully materialized → ~O(L) VRAM
            act_gb = round(32 * 8 * self.qcfg.sequence_length * 128 * 2 * 2 / 1e9, 2)
        else:
            # Standard attention: O(L²)
            act_gb = round(32 * 8 * (self.qcfg.sequence_length ** 2) * 2 / 1e9, 2)

        free_vram_b, total_vram_b = torch.cuda.mem_get_info(0)
        total_vram_gb = total_vram_b / 1e9
        free_vram_gb = free_vram_b / 1e9
        free_ram_gb = psutil.virtual_memory().available / 1e9

        log.info(
            "[PREFLIGHT] 추정: 가중치=%.1fGB  활성화=%.2fGB  attention=%s",
            weight_gb, act_gb, ATTN_IMPL,
        )
        log.info(
            "[PREFLIGHT] 가용: VRAM=%.1f/%.1fGB  RAM=%.1fGB",
            free_vram_gb, total_vram_gb, free_ram_gb,
        )

        safe = True
        if weight_gb > total_vram_gb:
            log.warning(
                "[PREFLIGHT] 모델(%.1fGB)이 단일 VRAM(%.1fGB)을 초과합니다. "
                "CPU 오프로딩이 활성화됩니다 — WSL2 메모리가 충분한지 확인하세요 "
                "(권장: memory=10GB in .wslconfig).",
                weight_gb, total_vram_gb,
            )
            safe = False
        if weight_gb > total_vram_gb + free_ram_gb:
            log.warning(
                "[PREFLIGHT] VRAM+RAM(%.1fGB)이 모델(%.1fGB)을 담기에 부족합니다. "
                "LOCAL_MODE=1 설정 또는 WSL2 메모리 증설이 필요합니다.",
                total_vram_gb + free_ram_gb, weight_gb,
            )
        return safe

    def _load_calibration_data(self):
        from datasets import load_dataset
        from transformers import AutoTokenizer

        log.info(
            "캘리브레이션 데이터 로드: %s/%s (samples=%d, seq_len=%d)",
            self.qcfg.calibration_dataset,
            self.qcfg.calibration_dataset_config,
            self.qcfg.calibration_samples,
            self.qcfg.sequence_length,
        )
        dataset = load_dataset(
            self.qcfg.calibration_dataset,
            self.qcfg.calibration_dataset_config,
            split="train",
        )
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id, token=self.cfg.hf_token)

        # 개별 줄이 sequence_length를 넘는 경우만 받으면(이전 방식) 짧은 줄이 대부분인
        # wikitext에서 표본이 굶어 죽는다(128 요청 → 30개). 대신 코퍼스 전체를 토큰으로
        # 이어붙인 뒤 sequence_length 단위로 잘라 정확히 calibration_samples개의 청크를 만든다.
        seq_len = self.qcfg.sequence_length
        target_tokens = self.qcfg.calibration_samples * seq_len

        token_buffer = []
        for text in dataset["text"]:
            if not text.strip():
                continue
            token_buffer.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
            if len(token_buffer) >= target_tokens:
                break

        samples = []
        for i in range(self.qcfg.calibration_samples):
            chunk = token_buffer[i * seq_len:(i + 1) * seq_len]
            if len(chunk) < seq_len:
                break  # 코퍼스가 모자라면 만들 수 있는 만큼만
            samples.append(tokenizer.decode(chunk))

        log.info("캘리브레이션 표본 %d개 확보 (각 ~%d토큰)", len(samples), seq_len)
        return samples, tokenizer

    @abstractmethod
    def quantize(self):
        ...

    @abstractmethod
    def get_vllm_kwargs(self) -> dict:
        """Return kwargs to pass to vllm.LLM() for this quantization."""
        ...
