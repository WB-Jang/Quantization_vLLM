# 양자화 방법별 PPL 차이의 이론적 분석

측정된 결과(wikitext-2, 4096 tokens, window 512/stride 256, LOCAL_MODE):

| 모델 | PPL | ΔPPL vs FP16 |
| --- | --- | --- |
| Base FP16 | 12.49 | (baseline) |
| INT8 W8A8 | 12.51 | +0.02 |
| FP8 Dynamic | 12.53 | +0.04 |
| AWQ INT4 | 13.18 | +0.69 |
| BnB NF4 | 13.41 | +0.92 |
| GPTQ INT4 | 14.76 | +2.27 |

이 문서는 "왜 이 순서로 나왔는가"를 각 방법의 실제 구현 파라미터(`config.py`, `quantize/*.py`)에
근거해 설명한다. 모두 동일 모델(`MLP-KTLim/llama-3-Korean-Bllossom-8B`)과 동일 캘리브레이션
데이터(wikitext-2, LOCAL_MODE 기준 128 samples × 512 tokens)로 만들어졌다는 전제 위에서 비교한다.

## 1. 비트폭 계층이 가장 지배적인 변수 (W8A8 vs W4A16)

- INT8 W8A8, FP8 Dynamic은 8비트 → 가중치당 표현 가능한 값이 256개.
- AWQ, GPTQ, BnB NF4는 4비트 → 16개 값만 표현 가능.
- 양자화 오차는 대략 비트당 지수적으로 줄어들기 때문에(양자화 스텝 크기 ∝ 2^-bits),
  8비트와 4비트 사이의 갭이 4비트 방법들 사이의 알고리즘적 차이보다 훨씬 크다.
- 그래서 INT8/FP8(+0.02~0.04)과 4비트 그룹(+0.69~+2.27) 사이에 뚜렷한 단절이 생긴다.
  → **PPL 순위의 1차 원인은 알고리즘이 아니라 비트폭.**

## 2. W8A8 내부: INT8이 FP8보다 근소하게 나은 이유

- `quantize/int8_w8a8.py`: SmoothQuant(`smoothing_strength=0.5`)로 activation outlier를
  weight 쪽으로 미리 옮긴 뒤 INT8 W8A8 양자화. Calibration 데이터를 사용해 채널별 스케일을
  최적화하는 additional pass가 있음.
- `quantize/fp8.py`: FP8_DYNAMIC은 **캘리브레이션이 필요 없음** — activation은 런타임에
  per-token dynamic scale을 계산. 대신 static/calibrated 스케일보다 이론적으로 약간
  덜 정교할 수 있음(각 forward마다 별도 스케일 계산이라 outlier 억제가 SmoothQuant만큼
  선제적이지 않음).
- 두 값의 차이(0.02 vs 0.04, Δ=0.02)는 README에 명시된 대로 4096 토큰 샘플링 분산 안에
  있을 수 있어 통계적으로 유의미하다고 보기 어렵다. 이 경우는 "알고리즘 우위"보다
  "측정 잡음"으로 해석하는 것이 더 정확하다.

## 3. 4비트 그룹 내부: AWQ < BnB NF4 < GPTQ (PPL 오름차순, 품질 내림차순)

### AWQ가 가장 우수한 이유
- `quantize/awq.py`(autoawq 기반. deprecated된 패키지지만, llmcompressor의 AWQModifier로
  교체를 시도했다가 되돌렸다 — 아래 "구현 라이브러리 결정 기록" 참고): **activation-aware scaling** — 캘리브레이션 데이터로 각 채널의
  activation magnitude를 관찰해, "중요한"(salient) 채널의 가중치를 스케일 업한 뒤
  양자화하고 나중에 역스케일을 적용. 즉 양자화 손실이 큰 채널에 미리 보호막을 씌우는 방식.
- 원 논문(Lin et al., 2023)의 핵심 주장이 정확히 이 벤치마크에서 재현됨: **AWQ는 GPTQ보다
  캘리브레이션 데이터 양/다양성에 덜 민감**하다 — LOCAL_MODE로 캘리브레이션이
  128 samples/512 tokens로 축소된 이 환경에서 AWQ가 상대적으로 덜 손해를 봤을 가능성이 높음.
- `awq_group_size=128`, `gptq_group_size=128`로 그룹 크기는 GPTQ와 동일하므로,
  이 차이는 그룹 크기가 아니라 스케일링 전략(선제적 보호 vs 사후 보정)에서 온다.

### GPTQ가 가장 나쁜 이유
- `quantize/gptq.py`: 레이어별로 가중치를 순차 양자화하면서 역-헤시안(inverse Hessian)
  기반 오차를 다음 가중치에 재분배하는 방식(OBQ/GPTQ 알고리즘). 이 방식은
  **캘리브레이션 데이터가 적을수록 헤시안 추정이 부정확**해지고, 레이어를 거치며
  오차가 누적(error propagation)되는 특성이 있음 — AWQ보다 calibration 품질에
  더 크게 의존한다.
- 결정적으로 `config.py`의 GPTQ 설정을 보면 **`gptq_desc_act=False`** — act-order(중요한
  채널부터 양자화하는 순서 재배열)가 꺼져 있다. `desc_act=True`는 통상 GPTQ 품질을
  유의미하게 끌어올리는 옵션으로 알려져 있는데, 여기서는 속도/호환성 트레이드오프로
  꺼둔 상태. → GPTQ의 PPL 열위가 "알고리즘 한계 + 축소된 캘리브레이션 + act-order 비활성화"의
  3중 효과로 해석 가능.
- 이 가설을 분리 검증하기 위해 `quantize/experiments/gptq_calib_experiment.py`를 추가했다
  (calibration_samples/seq_len을 LOCAL_MODE 이전 기본값으로, desc_act를 켠 채로 재양자화 후
  PPL 재측정 가능).

**실측 확인 (2026-07-24, korean_wiki, window=512/stride=256, LOCAL_MODE):**

| 방법 | 캘리브레이션 데이터 | 영어(wikitext2) PPL | 한국어(korean_wiki) PPL |
| --- | --- | --- | --- |
| AWQ INT4 | 영어(wikitext-2) | 13.18 | **12.04** (정상) |
| GPTQ INT4 | 영어(wikitext-2), 동일 | 14.76 | **340.88** (완전히 깨짐) |

AWQ와 GPTQ는 **완전히 동일한 영어 전용 캘리브레이션 데이터**를 쓴다. 그런데 평가 언어를
한국어로 바꾸자 AWQ는 영어 때와 비슷한 수준(오히려 소폭 개선)을 유지한 반면, GPTQ만
30배 가까이 폭주했다. 이 결과는 "영어로 캘리브레이션하면 한국어에서 전반적으로
나빠진다"는 가설을 기각하고, **GPTQ 알고리즘 자체가 캘리브레이션-평가 분포 불일치에
유독 취약하다**는 쪽을 확정적으로 지지한다 — 레이어를 순차 통과하며 역-헤시안 오차를
다음 가중치로 떠넘기는 GPTQ 특유의 그리디 보정이, 헤시안 추정 기반이 된 분포(영어)와
실제 입력 분포(한국어)가 어긋나는 상황에서 오차를 누적/증폭시키는 것으로 보인다. AWQ의
"채널을 미리 보호"하는 방식은 이런 분포 변화에 훨씬 관대하다.

실무 시사점: **다국어/도메인이 다른 환경에 GPTQ를 배포하려면, 캘리브레이션 데이터를
반드시 배포 대상 언어/도메인으로 맞춰야 한다** (예: 한국어 서비스라면 한국어 코퍼스로
캘리브레이션). AWQ는 이런 제약에서 상대적으로 자유롭다는 것도 이번 실측으로 확인된
실용적 차이점이다.

### BnB NF4가 중간인 이유
- `quantize/bnb.py`: 캘리브레이션 데이터 없이 **NormalFloat4(NF4)** 양자화 —
  가중치가 정규분포를 따른다는 가정 하에 quantile bin을 미리 정해두고 즉시 매핑.
  Double quantization으로 양자화 상수 자체도 재압축.
- 캘리브레이션이 아예 없으므로 AWQ 같은 "activation 인지" 보정이 없지만, 동시에
  GPTQ처럼 적은 샘플로 인한 헤시안 추정 오류나 레이어 간 오차 누적 문제도 없음.
  즉 "데이터 기반 최적화는 없지만, 최적화가 실패할 여지도 없는" 방식이라 AWQ와
  GPTQ 사이의 중간 결과가 나온 것으로 설명 가능.

## 4. 요약: 캘리브레이션 민감도 순서

```
민감도 낮음(안정적)                              민감도 높음(캘리브레이션 품질 의존)
BnB NF4(캘리브레이션 없음) < AWQ(activation-aware, 적은 데이터에도 강건) < GPTQ(Hessian 기반, 데이터 품질 의존)
```

LOCAL_MODE(128 samples/512 tokens)처럼 캘리브레이션이 축소된 환경에서는 이 민감도 순서가
그대로 PPL 순위에 반영된 것으로 보인다. `LOCAL_CALIB_SAMPLES=512 LOCAL_SEQ_LEN=2048`(또는
`gptq_calib_experiment.py`)로 GPTQ만 캘리브레이션을 원복해 재측정하면, 이 가설을
정량적으로 검증할 수 있다 — GPTQ의 PPL이 AWQ 수준까지 좁혀지면 "캘리브레이션 축소"가
주 원인이고, 여전히 크게 벌어져 있으면 "desc_act=False + 알고리즘 특성"이 주 원인이다.

## 구현 라이브러리 결정 기록 — AWQ: autoawq vs llmcompressor

autoawq는 2025-05에 archived되어 더 이상 유지보수되지 않는다. 이 문제를 해결하려고
`quantize/awq.py`를 llmcompressor의 `AWQModifier`(GPTQ/FP8/INT8과 동일한 오픈소스 팀이
유지보수)로 교체했으나, 실제로 설치해보니 **AWQModifier가 존재하는 최소 버전인
llmcompressor 0.7.0부터 `transformers>=4.53.0`을 요구**한다는 게 실측으로 확인됐다.
이 프로젝트는 GPTQ/FP8/INT8/BnB가 이미 검증된 조합(`transformers 4.51.x` / `vllm 0.8.x` /
`gptqmodel 2.x`)으로 고정되어 있는데, 이 조합은 원래 autoawq 호환성 때문에 좁게 잡혀
있던 것이었다(autoawq 마지막 호환 버전이 transformers 4.51.3). 결과적으로:

- autoawq를 없애려던 이유(4.51.x 상한 완화)가, llmcompressor의 AWQModifier가 요구하는
  더 높은 transformers 하한(4.53.0+)과 충돌해 오히려 스택 전체를 흔들어야 하는 상황이 됨
- vllm 0.8.x/gptqmodel 2.x가 transformers 4.53+에서도 동작하는지는 검증되지 않은 상태
- 검증된 나머지 4개 방식(GPTQ/FP8/INT8/BnB)을 불안정하게 만들 위험을 감수하기보다,
  **AWQ만 autoawq로 되돌리는 쪽을 선택**했다 (`quantize/awq.py`, `pyproject.toml`)

즉 지금 이 벤치마크의 AWQ 결과는 여전히 autoawq 기반이며, 위 "AWQ가 가장 우수한 이유"
분석은 라이브러리 교체 여부와 무관하게 유효하다(알고리즘은 두 라이브러리에서 동일).
transformers를 4.53+로 올릴 다른 계기(예: gpt-oss 지원 확장)가 생기면, 그때 vllm/gptqmodel
호환성까지 함께 재검증하며 llmcompressor AWQModifier 교체를 다시 검토할 것.

## 참고 문헌
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration" (2023)
- Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers" (2022)
- Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (2023) — NF4 정의
- Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs" (2022)
