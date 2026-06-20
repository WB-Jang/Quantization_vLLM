import logging

from .base import ATTN_IMPL, BaseQuantizer

log = logging.getLogger(__name__)


class FP8Quantizer(BaseQuantizer):
    """
    FP8 (E4M3) Weight+Activation quantization via llmcompressor.
    Best throughput with minimal quality loss.
    RTX 4060 (Ada Lovelace) has native hardware FP8 support.
    """

    method = "fp8"

    def quantize(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # oneshot 위치는 llmcompressor 버전에 따라 top-level 또는 .transformers에 있음
        try:
            from llmcompressor import oneshot
        except ImportError:
            from llmcompressor.transformers import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier

        self._ensure_output_dir()
        self.check_memory_preflight()
        # FP8_DYNAMIC은 캘리브레이션 데이터가 필요 없음(아래 참고) — 토크나이저는 저장용으로만 로드
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id, token=self.cfg.hf_token)

        log.info("[FP8] Loading model: %s  (attn=%s)", self.cfg.model_id, ATTN_IMPL)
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

        recipe = QuantizationModifier(
            targets="Linear",
            scheme=self.qcfg.fp8_scheme,
            ignore=["lm_head"],
        )

        # FP8_DYNAMIC: 가중치 스케일은 가중치에서 직접 계산하고 활성화는 런타임에 per-token
        # 동적 양자화 → 별도 캘리브레이션 데이터셋이 불필요하다.
        log.info("[FP8] FP8 양자화 실행 (scheme=%s)...", self.qcfg.fp8_scheme)
        oneshot(model=model, recipe=recipe)

        log.info("[FP8] 저장 → %s", self.output_dir)
        model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[FP8] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "fp8",
            "dtype": "bfloat16",
        }
