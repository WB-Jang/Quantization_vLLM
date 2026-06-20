import logging
import os

from .base import ATTN_IMPL, BaseQuantizer

log = logging.getLogger(__name__)

_DISK_OFFLOAD = os.getenv("AWQ_DISK_OFFLOAD", "0").strip().lower() in ("1", "true", "yes")
_OFFLOAD_DIR = os.getenv("AWQ_OFFLOAD_DIR", "/tmp/awq_offload")


class AWQQuantizer(BaseQuantizer):
    """
    Activation-aware Weight Quantization (INT4 W4A16).
    Best quality INT4 format for vLLM. Requires calibration data.
    """

    method = "awq"

    def quantize(self):
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        self._ensure_output_dir()
        self.check_memory_preflight()

        # Load calibration data first so LOCAL_MODE settings are applied
        samples, _ = self._load_calibration_data()
        log.info("[AWQ] Calibration: %d samples, seq_len=%d", len(samples), self.qcfg.sequence_length)

        log.info("[AWQ] Loading model: %s  (attn=%s)", self.cfg.model_id, ATTN_IMPL)
        model = AutoAWQForCausalLM.from_pretrained(
            self.cfg.model_id,
            token=self.cfg.hf_token,
            low_cpu_mem_usage=True,
            max_memory={0: "7GiB", "cpu": "8GiB"},
            offload_folder=_OFFLOAD_DIR if _DISK_OFFLOAD else None,
            offload_state_dict=_DISK_OFFLOAD,
            attn_implementation=ATTN_IMPL,
        )
        if _DISK_OFFLOAD:
            log.info("[AWQ] 디스크 오프로딩 활성화 → %s (느림)", _OFFLOAD_DIR)

        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.model_id,
            token=self.cfg.hf_token,
        )

        quant_config = {
            "zero_point": self.qcfg.awq_zero_point,
            "q_group_size": self.qcfg.awq_group_size,
            "w_bit": self.qcfg.awq_bits,
            "version": "GEMM",
        }

        log.info("[AWQ] 양자화 실행 (bits=%d, group_size=%d)...", self.qcfg.awq_bits, self.qcfg.awq_group_size)
        model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=samples,           # LOCAL_MODE samples 설정 적용
            max_calib_seq_len=self.qcfg.sequence_length,  # LOCAL_MODE seq_len 적용
        )

        log.info("[AWQ] 저장 → %s", self.output_dir)
        import torch
        torch.cuda.empty_cache()
        model.save_quantized(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[AWQ] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "awq",
            "dtype": "float16",
        }
