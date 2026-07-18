import logging

from .base import ATTN_IMPL, BaseQuantizer

log = logging.getLogger(__name__)


class AWQQuantizer(BaseQuantizer):
    """
    Activation-aware Weight Quantization (INT4 W4A16) via llmcompressor.

    autoawq 패키지는 2025-05에 archived되어 더 이상 유지보수되지 않는다(transformers
    4.54+에서 PytorchGELUTanh 제거로 import 자체가 깨짐). vLLM 팀이 유지보수하는
    llmcompressor의 AWQModifier로 교체했다 — activation-aware scaling 알고리즘은 동일하고,
    FP8/INT8 W8A8과 동일한 oneshot() 경로를 공유해 코드 일관성도 높아진다.
    """

    method = "awq"

    def quantize(self):
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            from llmcompressor import oneshot
        except ImportError:
            from llmcompressor.transformers import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        # llmcompressor 버전에 따라 AWQModifier 위치가 다르다 — 둘 다 시도.
        try:
            from llmcompressor.modifiers.awq import AWQModifier
        except ImportError:
            from llmcompressor.modifiers.transform.awq import AWQModifier

        self._ensure_output_dir()
        self.check_memory_preflight()
        samples, tokenizer = self._load_calibration_data()

        # llmcompressor의 oneshot은 dataset 인자로 HF Dataset을 기대함(리스트 불가) — int8_w8a8.py와 동일 패턴.
        calibration_ds = Dataset.from_dict({"text": samples}).map(
            lambda s: tokenizer(s["text"], max_length=self.qcfg.sequence_length, truncation=True),
            remove_columns=["text"],
        )

        log.info("[AWQ] Loading model: %s  (attn=%s)", self.cfg.model_id, ATTN_IMPL)
        # max_memory로 GPU+CPU에만 배치 → accelerate의 disk 오프로딩을 차단한다.
        # (compressed_tensors는 disk weights_map을 지원하지 않음.) CPU 초과분은 WSL swap이 받아줌.
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model_id,
            device_map="auto",
            max_memory={0: "7GiB", "cpu": "22GiB"},
            torch_dtype="auto",
            token=self.cfg.hf_token,
            attn_implementation=ATTN_IMPL,
        )

        # 그룹 크기는 W4A16(_ASYM) 프리셋 관례상 128로 고정된다(qcfg.awq_group_size 기본값과 일치).
        # 다른 group_size가 필요하면 QuantizationScheme을 직접 구성해야 한다(현재 미지원).
        scheme = "W4A16_ASYM" if self.qcfg.awq_zero_point else "W4A16"
        recipe = [
            AWQModifier(duo_scaling="both"),
            QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"]),
        ]

        log.info("[AWQ] 양자화 실행 (bits=%d, scheme=%s)...", self.qcfg.awq_bits, scheme)
        oneshot(
            model=model,
            dataset=calibration_ds,
            recipe=recipe,
            max_seq_length=self.qcfg.sequence_length,
            num_calibration_samples=len(samples),
        )

        log.info("[AWQ] 저장 → %s", self.output_dir)
        model.save_pretrained(str(self.output_dir), save_compressed=True)
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[AWQ] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "compressed-tensors",
            "dtype": "float16",
        }
