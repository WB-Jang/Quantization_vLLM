"""
GPTQ만 calibration_samples / sequence_length / desc_act를 LOCAL_MODE 기본값과 다르게 주어
재양자화하는 실험 스크립트.

배경: 벤치마크에서 GPTQ INT4(PPL +2.27)가 AWQ INT4(PPL +0.69)보다 유의하게 나빴다.
두 방법 모두 group_size=128, calibration_samples=128(LOCAL_MODE), seq_len=512로 동일하게
돌았으므로, 이 차이가
  (a) LOCAL_MODE로 인한 캘리브레이션 축소(샘플 수/길이) 때문인지,
  (b) GPTQ desc_act=False(act-order 비활성화) 등 알고리즘 자체의 차이 때문인지
를 분리해서 보기 위한 스크립트. 기존 quantized_models/*_gptq 출력은 건드리지 않고
별도 태그가 붙은 디렉터리에 저장한다.

사용법:
    # LOCAL_MODE 기본값(128/512) 대신 원래 기본값(512/2048)으로 재양자화
    python -m quantize.experiments.gptq_calib_experiment --calibration-samples 512 --seq-len 2048

    # act-order까지 켜서 비교
    python -m quantize.experiments.gptq_calib_experiment --calibration-samples 512 --seq-len 2048 --desc-act

    # 결과 평가 (eval/perplexity.py가 GPTQ_MODEL_PATH override를 지원)
    GPTQ_MODEL_PATH=./quantized_models/MLP-KTLim--llama-3-Korean-Bllossom-8B_gptq_calibexp \\
        python eval/perplexity.py --models gptq_int4 --tag _calibexp
"""
import argparse
import logging
from pathlib import Path

from config import model_config, quant_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-samples", type=int, default=512,
                        help="GPTQ 전용 calibration sample 수 (LOCAL_MODE 기본값 128 대신 사용, default: 512)")
    parser.add_argument("--seq-len", type=int, default=2048,
                        help="GPTQ 전용 calibration sequence length (LOCAL_MODE 기본값 512 대신 사용, default: 2048)")
    parser.add_argument("--desc-act", action="store_true",
                        help="act-order(desc_act) 활성화 — 통상 GPTQ 품질을 높이지만 양자화 속도는 느려짐")
    parser.add_argument("--tag", default="_calibexp",
                        help="결과물을 기존 gptq 출력과 분리 저장하기 위한 디렉터리 suffix (default: _calibexp)")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("GPTQ calibration 실험: samples=%d seq_len=%d desc_act=%s",
              args.calibration_samples, args.seq_len, args.desc_act)
    log.info("(기존 벤치마크 조건: LOCAL_MODE 128 samples / 512 seq_len / desc_act=False)")
    log.info("=" * 60)

    # quant_config는 config.py에서 만들어진 싱글턴이고, BaseQuantizer.__init__의 기본 인자가
    # 이 객체를 참조로 고정해 두었으므로 속성만 덮어써야 GPTQQuantizer가 새 값을 실제로 사용한다.
    quant_config.calibration_samples = args.calibration_samples
    quant_config.sequence_length = args.seq_len
    quant_config.gptq_desc_act = args.desc_act

    from quantize.gptq import GPTQQuantizer
    quantizer = GPTQQuantizer()
    quantizer.output_dir = Path(model_config.output_base_dir) / (
        f"{quantizer._safe_model_name()}_gptq{args.tag}"
    )
    quantizer.quantize()

    log.info("완료 → %s", quantizer.output_dir)
    log.info("평가하려면: GPTQ_MODEL_PATH=%s python eval/perplexity.py --models gptq_int4 --tag %s",
              quantizer.output_dir, args.tag)


if __name__ == "__main__":
    main()
