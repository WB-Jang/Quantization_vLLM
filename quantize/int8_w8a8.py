import logging

from .base import ATTN_IMPL, BaseQuantizer

log = logging.getLogger(__name__)


class INT8W8A8Quantizer(BaseQuantizer):
    """
    INT8 W8A8 (SmoothQuant) quantization via llmcompressor.
    Quantizes both weights and activations to INT8.
    Requires NVIDIA GPU with Compute Capability >= 7.5 (Turing+).
    """

    method = "int8_w8a8"

    def quantize(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # oneshot 위치는 llmcompressor 버전에 따라 top-level 또는 .transformers에 있음
        try:
            from llmcompressor import oneshot
        except ImportError:
            from llmcompressor.transformers import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

        from datasets import Dataset

        self._ensure_output_dir()
        self.check_memory_preflight()
        samples, tokenizer = self._load_calibration_data()

        # llmcompressor의 oneshot은 dataset 인자로 HF Dataset을 기대함(리스트 불가).
        # input_ids가 이미 있는 Dataset을 넘기면 내부 토크나이즈 단계를 건너뛴다.
        calibration_ds = Dataset.from_dict({"text": samples}).map(
            lambda s: tokenizer(s["text"], max_length=self.qcfg.sequence_length, truncation=True),
            remove_columns=["text"],
        )

        log.info("[INT8 W8A8] Loading model: %s  (attn=%s)", self.cfg.model_id, ATTN_IMPL)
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

        # SmoothQuant migrates activation outliers to weights before INT8 quant
        recipe = [
            SmoothQuantModifier(smoothing_strength=self.qcfg.int8_smoothquant_alpha),
            QuantizationModifier(
                targets="Linear",
                scheme="W8A8",
                ignore=["lm_head"],
            ),
        ]

        log.info("[INT8 W8A8] INT8 캘리브레이션 실행 (%d samples, seq=%d)...",
                 len(calibration_ds), self.qcfg.sequence_length)
        oneshot(
            model=model,
            dataset=calibration_ds,
            recipe=recipe,
            max_seq_length=self.qcfg.sequence_length,
            num_calibration_samples=self.qcfg.calibration_samples,
        )

        log.info("[INT8 W8A8] 저장 → %s", self.output_dir)
        model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[INT8 W8A8] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "compressed-tensors",
            "dtype": "bfloat16",
        }
