# Quantization-vLLM

MLP-KTLim/llama-3-Korean-Bllossom-8B 모델을 다양한 양자화 방식으로 압축하고
vLLM으로 서빙하는 파이프라인. 로컬(RTX 4060 8GB / WSL2)과 RunPod A100 양쪽을 지원.

---

## 프로젝트 목적

- 동일 모델을 6가지 양자화 포맷으로 변환
- Perplexity(wikitext-2)로 품질 손실 정량 비교
- vLLM OpenAI 호환 API 서버로 서빙
- Docker + Poetry 기반 재현 가능한 환경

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

# 2. AWQ + GPTQ + FP8 양자화 (로컬 GPU)
docker compose up quantize

# 3. AWQ 모델 vLLM 서버 실행
docker compose up serve

# 4. Perplexity 평가
docker compose run --rm eval-ppl
```

> 상세 설치 및 설정은 [SETUP.md](SETUP.md) 참고.

---

## 환경 변수

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `HF_TOKEN` | HuggingFace 토큰 | 필수 |
| `RUNPOD_API_KEY` | RunPod 키 (원격 실행 시) | — |
| `METHODS` | 양자화 메서드 목록 | `awq gptq fp8` |
| `METHOD` | 서빙 메서드 | `awq` |
| `LOCAL_MODE` | 로컬 소형 GPU 최적화 | `0` |
| `AWQ_DISK_OFFLOAD` | AWQ 디스크 오프로딩 | `0` |

**LOCAL_MODE=1** 시 캘리브레이션 자동 축소 (RTX 4060 8GB / WSL2 대응):

| 파라미터 | 기본값 | LOCAL_MODE=1 |
|---------|--------|--------------|
| calibration_samples | 512 | 128 |
| sequence_length | 2048 | 512 |

---

## 프로젝트 구조

```
Quantization_vLLM/
├── Dockerfile              # CUDA 12.4.1 + Python 3.11 + Poetry
├── docker-compose.yml      # quantize / serve / benchmark / eval-ppl 서비스
├── pyproject.toml          # 의존성 (torch cu124 버전 상한 포함)
├── config.py               # 모델·RunPod·양자화 설정
├── main.py                 # 오케스트레이터 (양자화 + 서빙 진입점)
├── runpod_connect.py       # RunPod Pod 생성 및 SSH 관리
├── quantize/
│   ├── base.py             # BaseQuantizer (memory preflight, calibration, ATTN_IMPL)
│   ├── awq.py
│   ├── gptq.py
│   ├── bnb.py
│   ├── fp8.py
│   ├── int8_w8a8.py
│   ├── aqlm.py
│   └── squeezellm.py
├── serve/
│   └── vllm_server.py      # vLLM 추론 서버 + OpenAI API 래퍼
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

---

## 알려진 제약

| 환경 | 제약 | 우회 방법 |
|------|------|----------|
| WSL2 RAM 12GB | Base/FP8/INT8 모델이 8GB VRAM 초과 → CPU 오프로딩 | `LOCAL_MODE=1`, `.wslconfig` memory=10GB |
| RTX 4060 8GB | AQLM 양자화 불가 | RunPod A100 사용 |
| AWQ 메모리 부족 | OOM 발생 시 | `AWQ_DISK_OFFLOAD=1` |
| Perplexity OOM | 모델 간 GPU 메모리 미해제 | `eval/perplexity.py`는 subprocess spawn으로 격리 |

---

## Docker 서비스 목록

```bash
docker compose up quantize          # 양자화 (기본: awq gptq fp8)
METHODS="fp8" docker compose up quantize

docker compose up serve             # vLLM API 서버 (기본: awq)
METHOD=gptq docker compose up serve

docker compose up benchmark         # 양자화 + 추론 벤치마크

docker compose run --rm eval-ppl    # Perplexity 평가 (전체 모델)
docker compose run --rm eval-ppl \
  poetry run python /app/eval/perplexity.py \
  --models awq_int4 gptq_int4 --merge   # 특정 모델만 재측정
```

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
3. **GPTQ 캘리브레이션 실험**: `quantize/experiments/gptq_calib_experiment.py` — GPTQ만
   LOCAL_MODE 기본값(128/512) 대신 원래 값(512/2048)으로, 필요시 `--desc-act`까지 켜서
   재양자화 후 PPL을 비교해 "캘리브레이션 축소 vs 알고리즘 한계" 가설을 분리 검증.
4. **더 큰 모델 / MoE RunPod Serverless 서빙**: `runpod_serverless/`(handler.py, Dockerfile) +
   `serve/runpod_client.py`, MoE용 `quantize/moe_fp8.py` 추가. 자세한 아키텍처, RAM/VRAM
   추정치, 남은 수동 배포 단계는 [`docs/runpod_serverless_plan.md`](docs/runpod_serverless_plan.md) 참고.
