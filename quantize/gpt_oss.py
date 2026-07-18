"""
gpt-oss-20b — "더 큰 모델" 후보 (20.9B total / 3.6B active, MoE).

이 모델은 OpenAI가 배포 시점에 이미 MXFP4(4.25bit)로 사전 양자화해 공개했다. 게다가
transformers의 GptOssTopKRouter/전문가(expert) 구현은 nn.Linear가 아니라 배치된
nn.Parameter + F.linear 커스텀 연산이라, 이 프로젝트의 AWQ/GPTQ/FP8/INT8 파이프라인
(모두 `targets="Linear"`로 nn.Linear 서브모듈을 스캔)이 애초에 라우터/전문가 가중치를
찾지 못한다 — 즉 재양자화 자체가 이 모델 구조와 맞지 않는다.

그래서 이 모듈은 실제 양자화를 수행하지 않는다. 토크나이저만 캐시하고, vLLM이 체크포인트의
quantization_config(mxfp4)를 자동 인식해 그대로 서빙하도록 model id를 넘긴다.
docs/runpod_plan.md 참고 — 네이티브 MXFP4 기준 단일 GPU 16GB VRAM으로 서빙 가능.
"""
import logging
import os
from pathlib import Path

from .base import BaseQuantizer

log = logging.getLogger(__name__)

GPT_OSS_MODEL_ID = os.environ.get("GPT_OSS_MODEL_ID", "openai/gpt-oss-20b")


class GptOssQuantizer(BaseQuantizer):
    method = "gpt_oss"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_id = GPT_OSS_MODEL_ID
        self.output_dir = Path(self.cfg.output_base_dir) / (
            f"{self.model_id.replace('/', '--')}_{self.method}"
        )

    def quantize(self):
        from transformers import AutoTokenizer

        self._ensure_output_dir()
        log.info(
            "[gpt-oss] %s는 이미 MXFP4로 사전 양자화되어 있어 재양자화하지 않습니다 — "
            "토크나이저만 캐시하고 가중치는 vLLM이 HF Hub에서 직접 로드합니다. "
            "네이티브 MXFP4 기준 VRAM ~16GB 필요(로컬 8GB 불가, RunPod 권장).",
            self.model_id,
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=self.cfg.hf_token)
        tokenizer.save_pretrained(str(self.output_dir))
        log.info("[gpt-oss] 완료.")

    def get_vllm_kwargs(self) -> dict:
        return {
            "model": self.model_id,  # 로컬 경로가 아니라 HF Hub ID — vLLM이 직접 다운로드
            "dtype": "auto",
        }
