import logging

from .base import BaseQuantizer

log = logging.getLogger(__name__)


class GPTQQuantizer(BaseQuantizer):
    """
    GPTQ: Layer-by-layer weight quantization (INT4 W4A16).
    High compatibility; slightly lower quality than AWQ in most benchmarks.
    """

    method = "gptq"

    def quantize(self):
        from gptqmodel import GPTQModel, QuantizeConfig

        self._ensure_output_dir()
        self.check_memory_preflight()
        samples, tokenizer = self._load_calibration_data()

        quant_config = QuantizeConfig(
            bits=self.qcfg.gptq_bits,
            group_size=self.qcfg.gptq_group_size,
            damp_percent=self.qcfg.gptq_damp_percent,
            desc_act=self.qcfg.gptq_desc_act,
        )

        log.info("[GPTQ] Loading model: %s", self.cfg.model_id)
        # HF_TOKEN은 환경변수로 자동 인식됨 — GPTQModel kwargs에 직접 전달 시 __init__() 오류 발생.
        # attn_implementation도 넘기면 안 됨: gptqmodel 2.x가 이 kwarg를
        # snapshot_download()까지 그대로 전달해 TypeError가 난다(attention은 내부에서 선택).
        model = GPTQModel.load(
            self.cfg.model_id,
            quant_config,
        )

        log.info("[GPTQ] 캘리브레이션 데이터 토크나이즈 (%d samples)...", len(samples))
        # gptqmodel 2.x는 각 example을 plain dict로 보고 example["input_ids"]를 꺼낸다.
        # BatchEncoding은 거부하고(이전 에러), return_tensors="pt"의 2D 텐서도 인덱싱에서 깨진다.
        # → dict(...)로 평범한 dict(1D input_ids 리스트)를 만들어 넘긴다.
        tokenized = [
            dict(
                tokenizer(
                    s,
                    max_length=self.qcfg.sequence_length,
                    truncation=True,
                )
            )
            for s in samples
        ]

        log.info("[GPTQ] 양자화 실행 (bits=%d, group_size=%d)...",
                 self.qcfg.gptq_bits, self.qcfg.gptq_group_size)
        model.quantize(tokenized)

        log.info("[GPTQ] 저장 → %s", self.output_dir)
        model.save(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[GPTQ] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": str(self.output_dir),
            "quantization": "gptq",
            "dtype": "float16",
        }
