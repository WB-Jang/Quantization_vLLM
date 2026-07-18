"""
MoE(Mixture-of-Experts) 모델 FP8 W8A8 양자화 — llmcompressor 기반.

Dense 모델(Llama-3-Korean-Bllossom-8B) 파이프라인과의 핵심 차이:

1. 라우터(게이트) 레이어는 양자화에서 제외한다.
   MoE는 토큰마다 라우터가 일부 전문가(expert)만 선택하는데, 라우터 자체를 양자화하면
   라우팅 결정이 흔들려 어떤 전문가가 선택되는지가 바뀔 수 있다. lm_head와 마찬가지로
   ignore 목록에 추가한다.

2. 캘리브레이션 시 모든 전문가가 최소 1회 이상 데이터를 봐야 한다.
   토큰 라우팅 특성상 캘리브레이션 샘플 수가 적으면 일부 전문가는 한 번도 activation을
   관측하지 못해 quantization scale이 비어(zero/garbage) 있을 수 있다. llmcompressor
   0.4+는 지원 아키텍처(Mixtral 등)에 대해 oneshot() 내부에서 모든 전문가가 캘리브레이션
   토큰을 보도록 임시로 라우팅을 우회하는 보정을 자동 적용한다 — 별도 처리 불필요.
   단, 이 보정이 있어도 calibration_samples가 극단적으로 적으면 희귀 전문가는 여전히
   under-calibrated될 수 있으므로, Dense 모델보다 calibration_samples를 넉넉히 잡는 것을 권장한다.

3. 가중치 총량이 dense 8B보다 훨씬 크다 (예: Mixtral-8x7B는 활성 파라미터 ~13B이지만
   전체 저장 파라미터는 8개 전문가를 모두 담아야 하므로 ~47B → FP16 기준 ~94GB).
   RTX 4060 8GB로는 로드조차 불가능 — RunPod A100/H100 Pod에서만 실행 가능하다.
   (자세한 RAM/VRAM 추정은 docs/runpod_serverless_plan.md 참고.)

이 모듈은 로컬(8GB)에서 실행하지 않는다는 전제로 작성되었으며, base.py의
check_memory_preflight()(dense 8B 기준 하드코딩)는 MoE에 맞지 않아 호출하지 않고
자체 경고만 출력한다.
"""
import logging
import os

from .base import ATTN_IMPL, BaseQuantizer

log = logging.getLogger(__name__)

# Bllossom 8B(dense)와 다른 모델이므로 별도 env var로 오버라이드.
MOE_MODEL_ID = os.environ.get("MOE_MODEL_ID", "mistralai/Mixtral-8x7B-Instruct-v0.1")

# 아키텍처별 라우터 모듈 이름 패턴 (HF transformers 기준).
# 다른 MoE 모델(Qwen2MoE, DeepSeek-MoE 등)을 쓰려면 이 매핑에 추가한다.
_ROUTER_IGNORE_PATTERNS = {
    "mixtral": ["re:.*block_sparse_moe.gate$"],
    "qwen2_moe": ["re:.*mlp.gate$", "re:.*mlp.shared_expert_gate$"],
}


def _router_ignore_pattern(model_id: str) -> list[str]:
    lowered = model_id.lower()
    for key, patterns in _ROUTER_IGNORE_PATTERNS.items():
        if key.replace("_", "") in lowered.replace("-", "").replace("_", ""):
            return patterns
    log.warning(
        "[MoE FP8] '%s'에 대한 라우터 무시 패턴을 찾지 못했습니다. "
        "_ROUTER_IGNORE_PATTERNS에 아키텍처를 추가하세요 — 그렇지 않으면 "
        "라우터까지 양자화되어 라우팅이 깨질 수 있습니다.",
        model_id,
    )
    return []


class MoEFP8Quantizer(BaseQuantizer):
    """
    MoE 모델 FP8 W8A8 양자화 (RunPod A100/H100 전용 — 로컬 8GB 불가).
    """

    method = "moe_fp8"

    def __init__(self, *args, **kwargs):
        from pathlib import Path

        super().__init__(*args, **kwargs)
        # dense model_id(Bllossom)를 덮어써 MoE 전용 출력 경로를 쓴다.
        self.model_id = MOE_MODEL_ID
        self.output_dir = Path(self.cfg.output_base_dir) / (
            f"{self.model_id.replace('/', '--')}_{self.method}"
        )

    def quantize(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            from llmcompressor import oneshot
        except ImportError:
            from llmcompressor.transformers import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from datasets import Dataset

        self._ensure_output_dir()
        log.warning(
            "[MoE FP8] check_memory_preflight()는 dense 8B 기준이라 MoE에는 맞지 않아 건너뜁니다. "
            "%s는 FP16 기준 총 파라미터가 훨씬 큽니다 — RunPod A100 80GB+ 권장, "
            "필요 시 CPU 오프로딩용 시스템 RAM 100GB+ 확보. 자세한 내용은 "
            "docs/runpod_serverless_plan.md 참고.",
            self.model_id,
        )

        samples, tokenizer = self._load_calibration_data_for(self.model_id)

        calibration_ds = Dataset.from_dict({"text": samples}).map(
            lambda s: tokenizer(s["text"], max_length=self.qcfg.sequence_length, truncation=True),
            remove_columns=["text"],
        )

        ignore = ["lm_head"] + _router_ignore_pattern(self.model_id)
        log.info("[MoE FP8] Loading model: %s  (attn=%s)", self.model_id, ATTN_IMPL)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map="auto",
            torch_dtype="auto",
            token=self.cfg.hf_token,
            attn_implementation=ATTN_IMPL,
        )

        recipe = QuantizationModifier(targets="Linear", scheme=self.qcfg.fp8_scheme, ignore=ignore)

        log.info("[MoE FP8] FP8 양자화 실행 (scheme=%s, ignore=%s)...", self.qcfg.fp8_scheme, ignore)
        oneshot(
            model=model,
            dataset=calibration_ds,
            recipe=recipe,
            max_seq_length=self.qcfg.sequence_length,
            num_calibration_samples=len(samples),
        )

        log.info("[MoE FP8] 저장 → %s", self.output_dir)
        model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[MoE FP8] 완료.")

    def _load_calibration_data_for(self, model_id: str):
        """base.py의 _load_calibration_data()는 self.cfg.model_id(dense)로 토크나이즈하므로,
        MoE 모델 ID로 토크나이저를 새로 로드하는 버전이 필요하다."""
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.cfg.hf_token)
        dataset = load_dataset(
            self.qcfg.calibration_dataset, self.qcfg.calibration_dataset_config, split="train",
        )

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
                break
            samples.append(tokenizer.decode(chunk))

        log.info("[MoE FP8] 캘리브레이션 표본 %d개 확보 (각 ~%d토큰)", len(samples), seq_len)
        return samples, tokenizer

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "compressed-tensors",
            "dtype": "bfloat16",
        }
