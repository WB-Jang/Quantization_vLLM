# Quantization-vLLM

MLP-KTLim/llama-3-Korean-Bllossom-8B 모델을 다양한 양자화 방식으로 압축하고
vLLM으로 서빙하는 파이프라인. 로컬(RTX 4060 8GB / WSL2)과 RunPod A100 양쪽을 지원.

---

## 프로젝트 목적

- 동일 모델을 6가지 양자화 포맷으로 변환
- Perplexity(wikitext-2)로 품질 손실 정량 비교
- vLLM OpenAI 호환 API 서버로 서빙
- Poetry 기반 재현 가능한 환경 (Docker는 현재 제거됨 — vLLM 서빙 단계에서 재도입 예정)

---

## 지원 양자화 메서드

| 메서드 | 비트폭 | 구현 라이브러리 | 특징 |
|--------|--------|----------------|------|
| AWQ | W4A16 (INT4) | autoawq | Activation 기반 스케일 보정, 최고 품질 INT4 |
| GPTQ | W4A16 (INT4) | gptqmodel | 레이어별 역 헤시안 최적화 |
| FP8 Dynamic | W8A8 (FP8) | llmcompressor | 하드웨어 FP8 가속 (Ada Lovelace+) |
| INT8 W8A8 | W8A8 (INT8) | llmcompressor | SmoothQuant, 가중치+활성화 동시 양자화 |
| BitsAndBytes NF4 | W4A16 (NF4) | bitsandbytes | 캘리브레이션 불필요, on-the-fly 양자화 |
| AQLM | ~2bit | aqlm | 코드북 기반 극저비트 (A100 필요) |

---

## Perplexity 벤치마크 결과

**평가 조건**: wikitext-2 test set · sliding window 512 tokens / stride 256 · 4096 tokens

| 모델 | 디스크 | PPL | PPL 차이 | VRAM | 추론속도\* |
|------|--------|-----|---------|------|-----------|
| Base FP16 | ~16.0 GB | 12.49 | (baseline) | 6.29 GB | 느림 |
| INT8 W8A8 | ~8.5 GB | 12.51 | **+0.02** | 6.29 GB | 중간 |
| FP8 Dynamic | ~8.5 GB | 12.53 | **+0.04** | 6.29 GB | 중간 |
| AWQ INT4 | ~5.4 GB | 13.18 | +0.69 | 5.73 GB | **빠름** |
| BnB NF4 | ~5.0 GB | 13.41 | +0.92 | 5.71 GB | 빠름 |
| GPTQ INT4 | ~5.4 GB | 14.76 | +2.27 | 5.73 GB | 빠름 |

\* 로컬 RTX 4060 8GB 기준. A100 환경에서는 FP8이 가장 빠름.

**선택 가이드**

- 정확도 최우선 → **INT8 W8A8** 또는 **FP8** (손실 0.04 이하)
- 속도·크기 균형 → **AWQ INT4** (PPL +0.69, 추론 11초/4096tok)
- VRAM 4~5GB 제한 → **AWQ INT4** 또는 **BnB NF4**
- 극저비트 압축 → **AQLM** (A100 80GB 환경)

---

## 빠른 시작

```bash
# 1. 환경 변수 설정
cp .env.example .env
# .env에 HF_TOKEN 입력

# 2. Poetry 의존성 설치
poetry install --no-root --without gptq
printf 'torch==2.6.0\ntorchvision==0.21.0\ntransformers==4.51.3\n' > /tmp/constraints.txt
poetry run pip install --no-build-isolation -c /tmp/constraints.txt "gptqmodel>=2.0.0,<3.0.0"

# 3. AWQ + GPTQ + FP8 양자화 (로컬 GPU)
LOCAL_MODE=1 poetry run python main.py --skip-runpod --methods awq gptq fp8

# 4. AWQ 모델 vLLM 서버 실행
poetry run python main.py --skip-runpod --serve awq

# 5. Perplexity 평가
poetry run python eval/perplexity.py
```

> 상세 설치, RunPod 원격 실행, Poetry 가상환경 관리는 [SETUP.md](SETUP.md) 참고.

---

## 환경 변수

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `HF_TOKEN` | HuggingFace 토큰 | 필수 |
| `RUNPOD_API_KEY` | RunPod 키 (원격 실행 시) | — |
| `MODEL_ID` | 양자화 대상 모델 (더 큰 모델로 전환 시) | `MLP-KTLim/llama-3-Korean-Bllossom-8B` |
| `LOCAL_MODE` | 로컬 소형 GPU 최적화 | `0` |

**LOCAL_MODE=1** 시 캘리브레이션 자동 축소 (RTX 4060 8GB / WSL2 대응):

| 파라미터 | 기본값 | LOCAL_MODE=1 |
|---------|--------|--------------|
| calibration_samples | 512 | 128 |
| sequence_length | 2048 | 512 |

---

## 프로젝트 구조

```
Quantization_vLLM/
├── pyproject.toml          # 의존성 (torch cu124 버전 상한 포함) — Poetry로 직접 관리
├── poetry.lock             # 고정된 의존성 버전
├── config.py               # 모델·RunPod·양자화 설정
├── main.py                 # 오케스트레이터 (양자화 + 로컬/원격 서빙 진입점)
├── runpod_connect.py       # RunPod Pod 생성/SSH/Poetry 설치 관리 (Docker 이미지 불필요)
├── quantize/
│   ├── base.py             # BaseQuantizer (memory preflight, calibration, ATTN_IMPL)
│   ├── awq.py              # autoawq 기반 (llmcompressor AWQModifier는 transformers>=4.53.0 요구 → 스택 충돌로 보류)
│   ├── gptq.py
│   ├── bnb.py
│   ├── fp8.py
│   ├── int8_w8a8.py
│   ├── aqlm.py
│   ├── squeezellm.py
│   ├── moe_fp8.py          # MoE(Mixtral 등) FP8 — RunPod 전용
│   ├── gpt_oss.py          # gpt-oss-20b — 네이티브 MXFP4, 재양자화 없이 서빙
│   └── experiments/
│       └── gptq_calib_experiment.py
├── serve/
│   ├── vllm_server.py      # vLLM 추론 서버 + OpenAI API 래퍼 (로컬)
│   └── runpod_client.py    # RunPod Pod에서 띄운 서버 호출용 클라이언트
└── eval/
    └── perplexity.py       # Perplexity 벤치마크 (subprocess 격리)
```

---

## 의존성 핵심 버전

```
torch          2.6.0+cu124    # cu124 고정 — cu130 오염 방지
transformers   4.51.3         # autoawq 마지막 호환 버전
vllm           0.8.3
gptqmodel      2.2.0          # <3.0.0 상한 필수
autoawq        0.2.9
llmcompressor  0.4.1
bitsandbytes   0.49.2
```

> **왜 상한이 필요한가?** gptqmodel 7.x는 torch 2.8+/transformers 5.x 세대라
> vllm·autoawq·llmcompressor와 공존 불가. 상한 없이 설치하면 pip가 cu130 빌드의
> torch 2.12+를 끌어올려 전체 스택이 붕괴된다.
>
> **AWQ는 (한때 llmcompressor로 교체를 시도했지만) autoawq로 되돌렸다.** autoawq는
> 2025-05에 archived되어 유지보수되지 않지만, llmcompressor의 `AWQModifier`가 존재하는
> 최소 버전(0.7.0)부터 `transformers>=4.53.0`을 요구해서 이 프로젝트가 고정한
> transformers 4.51.x/vllm 0.8.x/gptqmodel 2.x 조합(GPTQ/FP8/INT8/BnB가 이미 검증된
> 스택)과 정면으로 충돌한다. 스택 전체를 흔드는 대신 AWQ만 autoawq로 유지하기로
> 결정했다 — 자세한 내용은 `docs/quantization_theory.md` 참고.

---

## 알려진 제약

| 환경 | 제약 | 우회 방법 |
|------|------|----------|
| WSL2 RAM 12GB | Base/FP8/INT8 모델이 8GB VRAM 초과 → CPU 오프로딩 | `LOCAL_MODE=1`, `.wslconfig` memory=10GB |
| RTX 4060 8GB | AQLM 양자화 불가 | RunPod A100 사용 |
| Perplexity OOM | 모델 간 GPU 메모리 미해제 | `eval/perplexity.py`는 subprocess spawn으로 격리 |

---

## 명령어 모음 (Poetry)

```bash
poetry run python main.py --skip-runpod --methods awq gptq fp8   # 양자화 (로컬)
poetry run python main.py --skip-runpod --serve awq              # vLLM API 서버 (로컬)
poetry run python main.py --skip-runpod --methods awq gptq fp8 --benchmark  # 양자화 + 벤치마크

poetry run python eval/perplexity.py                              # Perplexity 평가 (전체 모델)
poetry run python eval/perplexity.py --models awq_int4 gptq_int4 --merge  # 특정 모델만 재측정

poetry run python main.py --methods awq gptq fp8    # RunPod에서 실행 (--skip-runpod 없음)
poetry run python main.py --serve-remote awq        # RunPod에서 서빙
```

> Docker는 제거된 상태입니다. vLLM 서빙이 안정화되면 서빙 전용 이미지로 다시 도입할 예정입니다.

---

## 참고

- 모델: [MLP-KTLim/llama-3-Korean-Bllossom-8B](https://huggingface.co/MLP-KTLim/llama-3-Korean-Bllossom-8B)
- 캘리브레이션 데이터: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (wikitext-2-raw-v1)
- Perplexity 평가 데이터: wikitext-2 test split

---

## 진행 상황 업데이트

1. **한국어 데이터셋 평가**: `eval/perplexity.py`가 `--dataset korean_wiki`(wikimedia/wikipedia ko)를
   이미 지원. 여기에 `--max-len`/`--stride`/`--tag`를 추가해 컨텍스트 길이를 늘린 실험도
   같은 JSON에 나란히 저장 가능하도록 확장.
   ```bash
   python eval/perplexity.py --dataset korean_wiki --merge
   python eval/perplexity.py --max-len 1024 --stride 512 --tag _ctx1024 --merge
   ```
2. **양자화 방법별 PPL 이론 분석**: [`docs/quantization_theory.md`](docs/quantization_theory.md) —
   비트폭 계층, AWQ의 activation-aware scaling, GPTQ의 desc_act=False/캘리브레이션 민감도 등
   실제 `config.py`/`quantize/*.py` 파라미터에 근거한 분석.
3. **GPTQ 캘리브레이션 실험 — 실측으로 원인 확정**: korean_wiki 평가에서 GPTQ INT4가
   PPL 340.88로 완전히 깨지는 반면(영어 wikitext2에서는 14.76로 정상), **동일한 영어
   캘리브레이션을 쓰는 AWQ INT4는 한국어에서도 12.04로 멀쩡**했다 — "영어 캘리브레이션이
   한국어에 전반적으로 나쁘다"가 아니라 **GPTQ 알고리즘 자체가 캘리브레이션-평가 분포
   불일치에 유독 취약**하다는 게 실측으로 확정됨. 다국어/도메인이 다른 곳에 GPTQ를
   쓰려면 캘리브레이션 데이터를 배포 대상에 맞춰야 한다는 실무 시사점도 확인.
   `quantize/experiments/gptq_calib_experiment.py`로 desc_act/캘리브레이션 크기를 바꿔
   추가 검증 가능. 자세한 내용은 `docs/quantization_theory.md` 참고.
4. **더 큰 모델 / MoE RunPod 서빙**: `runpod_connect.py`가 Docker 이미지를 빌드/푸시하는
   대신 **Poetry로 그 자리에서 의존성을 설치**하도록 바뀌었다(`main.py --serve-remote`).
   MoE 재양자화는 `quantize/moe_fp8.py`(Mixtral 등, nn.Linear 전문가 아키텍처 전용).
   "더 큰 모델" 후보는 **LGAI-EXAONE/EXAONE-3.5-32B-Instruct**로 정했다 — dense
   아키텍처라 코드 변경 없이 `MODEL_ID` 환경변수만 바꿔 기존 AWQ/GPTQ/FP8/INT8 파이프라인에
   그대로 태울 수 있다(SETUP.md의 "더 큰 모델로 전환하기" 참고). gpt-oss-20b(`quantize/gpt_oss.py`)는
   MoE + 이미 MXFP4로 사전 양자화된 별개 사례로 남겨뒀다(재양자화 없이 서빙만).
   아키텍처/RAM/VRAM 추정치는 [`docs/runpod_plan.md`](docs/runpod_plan.md) 참고.
5. **AutoAWQ → llmcompressor 교체 시도 → 다시 autoawq로 롤백**: autoawq가 deprecated되어
   `quantize/awq.py`를 llmcompressor의 `AWQModifier`로 교체했으나, 실제로 설치해보니
   AWQModifier가 존재하는 최소 버전(llmcompressor 0.7.0)부터 `transformers>=4.53.0`을
   요구해서 이 프로젝트가 고정한 transformers 4.51.x/vllm 0.8.x/gptqmodel 2.x 조합과
   충돌함을 실측으로 확인했다. GPTQ/FP8/INT8/BnB가 이미 검증된 스택을 흔들지 않기 위해
   AWQ만 autoawq로 되돌렸다 — 지금 당장은 동작하지만, autoawq는 여전히 unmaintained라는
   점은 남아있는 리스크. `docs/quantization_theory.md`에 이 결정 배경을 기록해뒀다.
6. **Docker 완전 제거**: 로컬/RunPod 양쪽 모두 Poetry만으로 실행하도록 정리했다
   (`Dockerfile`/`docker-compose.yml`/`.dockerignore` 삭제). vLLM 서빙이 안정화되면
   서빙 전용 이미지로 Docker를 다시 도입할 예정 — 지금은 Poetry 명령을 그대로 쓰면 된다.
