# Quantization-vLLM 환경 설정 및 사용 가이드

Poetry만으로 로컬 GPU 환경을 관리합니다. (Docker는 현재 프로젝트에서 제거된 상태입니다 —
서빙 단계가 안정화되면 vLLM 서빙 전용으로 다시 도입할 예정입니다. 지금은 양자화/평가/서빙
전부 Poetry 가상환경에서 직접 실행합니다.)

---

## 목차

1. [사전 요구사항](#사전-요구사항)
2. [WSL2 메모리 설정 (WSL2 사용 시 필수)](#wsl2-메모리-설정-wsl2-사용-시-필수)
3. [빠른 시작](#빠른-시작)
4. [환경 변수 설정](#환경-변수-설정)
5. [양자화 실행](#양자화-실행)
6. [로컬 GPU 최적화 (LOCAL_MODE)](#로컬-gpu-최적화-local_mode)
7. [Flash Attention 2 자동 적용](#flash-attention-2-자동-적용)
8. [vLLM 서빙 (로컬)](#vllm-서빙-로컬)
9. [벤치마크 실행](#벤치마크-실행)
10. [RunPod 원격 실행 (초심자용)](#runpod-원격-실행-초심자용)
11. [더 큰 모델로 전환하기 (EXAONE-3.5-32B 등)](#더-큰-모델로-전환하기)
12. [Poetry 가상환경 관리 — 프로젝트 내부 vs 중앙 집중](#poetry-가상환경-관리)
13. [파일 구조](#파일-구조)
14. [트러블슈팅](#트러블슈팅)

---

## 사전 요구사항

| 필수 소프트웨어 | 확인 방법 |
|---|---|
| Python 3.11 | `python3.11 --version` |
| Poetry 1.8+ | `poetry --version` |
| NVIDIA 드라이버 + CUDA 12.4 런타임 (로컬 GPU 사용 시) | `nvidia-smi` |

**Poetry 미설치 시:**
```bash
curl -sSL https://install.python-poetry.org | python3 -
export PATH="$HOME/.local/bin:$PATH"   # ~/.bashrc에 추가해두면 편함
```

---

## WSL2 메모리 설정 (WSL2 사용 시 필수)

**Llama 3 8B 모델(FP16 약 16GB)을 로컬에서 양자화하려면 WSL2 기본 RAM(5.6GB)으로는 OOM이 발생합니다.**

Windows 호스트에서 `C:\Users\<사용자명>\.wslconfig` 파일을 생성(또는 수정):

```ini
[wsl2]
memory=10GB
swap=4GB
```

적용:
```powershell
wsl --shutdown
# 이후 WSL2 터미널을 다시 열면 적용됨
```

확인:
```bash
free -h   # Mem 행의 total이 ~9.8GB로 표시되면 성공
```

### 메모리 요구 사항 요약

| 구성 | 최소 RAM | 권장 RAM |
|---|---|---|
| BitsAndBytes | 4GB | 6GB |
| FP8 / INT8 W8A8 | 8GB | 10GB |
| AWQ / GPTQ | 8GB | 10GB |
| AQLM / 32B급 이상 | 로컬 불가 | RunPod A100 80GB |

---

## 빠른 시작

```bash
# 1. 저장소 받기
git pull   # 이미 클론되어 있다면

# 2. 환경 변수 파일 준비
cp .env.example .env
# .env 파일을 열어 HF_TOKEN 입력 (RunPod 쓸 거면 RUNPOD_API_KEY도)

# 3. 의존성 설치 (아래 "Poetry 가상환경 관리" 절에서 위치를 먼저 정하는 걸 권장)
poetry install --no-root --without gptq
printf 'torch==2.6.0\ntorchvision==0.21.0\ntransformers==4.51.3\n' > /tmp/constraints.txt
poetry run pip install --no-build-isolation -c /tmp/constraints.txt "gptqmodel>=2.0.0,<3.0.0"

# 4. AWQ + GPTQ + FP8 양자화 실행 (로컬 GPU, RTX 4060 8GB면 LOCAL_MODE 권장)
LOCAL_MODE=1 poetry run python main.py --skip-runpod --methods awq gptq fp8

# 5. 양자화 완료 후 vLLM API 서버 실행
poetry run python main.py --skip-runpod --serve awq
```

> **gptqmodel을 왜 따로 설치하나요?** gptqmodel은 빌드 시점에 torch가 이미 설치돼 있어야
> 하는 패키지라, `poetry install`에서 한꺼번에 해결이 안 됩니다. 그래서 `--without gptq`로
> 일단 나머지를 설치한 뒤, torch가 깔린 상태에서 `--no-build-isolation`으로 별도 설치합니다.
> (이 순서는 예전 `Dockerfile`이 하던 것과 동일 — 이제 로컬에서 직접 그 절차를 밟는 것뿐입니다.)

---

## 환경 변수 설정

`.env` 파일을 생성합니다 (`.env.example` 참고):

```bash
cp .env.example .env
```

| 변수 | 설명 | 기본값 |
|---|---|---|
| `HF_TOKEN` | HuggingFace API 토큰 | 필수 |
| `RUNPOD_API_KEY` | RunPod API 키 (원격 실행 시 필수) | — |
| `MODEL_ID` | 양자화 대상 모델 (기본 8B 대신 더 큰 모델로 전환할 때) | `MLP-KTLim/llama-3-Korean-Bllossom-8B` |
| `LOCAL_MODE` | 로컬 소형 GPU용 경량 캘리브레이션 (`1`/`0`) | `0` |
| `LOCAL_CALIB_SAMPLES` | LOCAL_MODE 시 캘리브레이션 샘플 수 | `128` |
| `LOCAL_SEQ_LEN` | LOCAL_MODE 시 시퀀스 길이 | `512` |
| `RUNPOD_GPU_TYPE_ID` | RunPod Pod GPU 종류 | `NVIDIA A100 80GB PCIe` |
| `RUNPOD_DISK_GB` / `RUNPOD_VOLUME_GB` | RunPod Pod 디스크/볼륨 크기 | `100` / `200` |
| `AWQ_DISK_OFFLOAD` | AWQ 캘리브레이션 시 디스크 오프로딩 활성화 (`1`/`0`, 메모리 부족 최후 수단) | `0` |

이 변수들은 `.env`에 넣어도 되고, 명령 앞에 붙여도 됩니다: `LOCAL_MODE=1 poetry run python main.py ...`

---

## 양자화 실행

### 기본 (AWQ + GPTQ + FP8 + INT8 W8A8 + BnB + AQLM + SqueezeLLM 중 지정한 것만)

```bash
poetry run python main.py --skip-runpod                      # 전체 (aqlm/squeezellm은 로컬 8GB 불가 — 아래 표 참고)
poetry run python main.py --skip-runpod --methods awq gptq fp8   # 특정 메서드만
```

### 지원하는 양자화 메서드

| 메서드 | 설명 | 로컬 가능 여부 |
|---|---|---|
| `bnb` | BitsAndBytes (NF4/FP4) — 캘리브레이션 불필요 | ✅ 항상 |
| `awq` | Activation-aware Weight Quantization (4-bit, autoawq) | ✅ LOCAL_MODE=1 |
| `gptq` | GPTQ (4-bit, calibration 기반) | ✅ LOCAL_MODE=1 |
| `fp8` | FP8 Dynamic quantization (llmcompressor) | ✅ LOCAL_MODE=1 |
| `int8_w8a8` | INT8 Weight+Activation (SmoothQuant) | ✅ LOCAL_MODE=1 |
| `aqlm` | Additive Quantization — 코드북 최적화 | ❌ A100 80GB 필요 |
| `squeezellm` | SqueezeLLM (소스에서 별도 설치 필요) | — |
| `moe_fp8` | MoE(Mixtral 등) FP8 | ❌ RunPod 전용 |
| `gpt_oss` | gpt-oss-20b 서빙 (재양자화 없음) | ❌ RunPod 전용 |

### 결과 확인

양자화된 모델은 `./quantized_models/` 디렉토리에 저장됩니다:
```
quantized_models/
└── MLP-KTLim--llama-3-Korean-Bllossom-8B_awq/
└── MLP-KTLim--llama-3-Korean-Bllossom-8B_gptq/
└── ...
```

---

## 로컬 GPU 최적화 (LOCAL_MODE)

**RTX 4060 8GB / WSL2 10GB 환경**처럼 VRAM+RAM이 모델 크기(16GB)에 근접할 때 사용합니다.

`LOCAL_MODE=1`을 설정하면 `config.py`의 `QuantizationConfig.__post_init__()`이 자동으로 캘리브레이션 파라미터를 축소합니다:

| 파라미터 | 기본값 | LOCAL_MODE=1 |
|---|---|---|
| `calibration_samples` | 512 | 128 (4× 감소) |
| `sequence_length` | 2048 | 512 (16× activation 절감) |

```bash
LOCAL_MODE=1 poetry run python main.py --skip-runpod --methods awq fp8
```

> AWQ는 autoawq 기반(`quantize/awq.py`)입니다 — llmcompressor의 AWQModifier로 교체를
> 시도했으나 그 최소 버전(0.7.0)이 `transformers>=4.53.0`을 요구해 이 프로젝트가 고정한
> vllm 0.8.x/gptqmodel 2.x 스택과 충돌해서 되돌렸습니다(`docs/quantization_theory.md` 참고).
> 메모리가 부족하면 우선 `LOCAL_MODE=1`로 캘리브레이션을 줄이고, 그래도 안 되면 최후
> 수단으로 `AWQ_DISK_OFFLOAD=1`(레이어별 디스크 오프로딩, 느림)을 씁니다:
> ```bash
> AWQ_DISK_OFFLOAD=1 LOCAL_MODE=1 poetry run python main.py --skip-runpod --methods awq
> ```

---

## Flash Attention 2 자동 적용

`quantize/base.py`는 `flash_attn` 패키지 설치 여부를 자동 감지하고, 모든 양자화 메서드에 최적의 attention 구현을 자동 선택합니다:

```
flash_attn 설치됨 → flash_attention_2 (O(L) VRAM, +15~30% 속도)
flash_attn 미설치  → sdpa (PyTorch 2.0+ 내장, O(L) VRAM, 추가 설치 불필요)
```

**Flash Attention 2는 표준 attention과 수학적으로 동치**이므로 양자화 품질에 영향을 주지 않습니다.
`flash_attn`을 쓰고 싶다면 `poetry run pip install flash-attn --no-build-isolation` (CUDA 컴파일에 시간이 걸립니다). 설치하지 않으면 자동으로 SDPA를 씁니다 — RTX 4060에서도 충분히 빠릅니다.

---

## vLLM 서빙 (로컬)

```bash
# AWQ 모델 서빙 (기본)
poetry run python main.py --skip-runpod --serve awq

# GPTQ 모델 서빙
poetry run python main.py --skip-runpod --serve gptq
```

### API 호출 예시

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MLP-KTLim/llama-3-Korean-Bllossom-8B",
    "prompt": "안녕하세요. 오늘 날씨는",
    "max_tokens": 100,
    "temperature": 0.7
  }'
```

---

## 벤치마크 실행

```bash
poetry run python main.py --skip-runpod --methods awq gptq fp8 --benchmark
```

벤치마크 결과는 `quantization_report.json`으로 저장되며, 터미널에도 표로 출력됩니다.

---

## RunPod 원격 실행 (초심자용)

RunPod을 처음 써본다면 이 절만 읽으면 됩니다. **Serverless(엔드포인트/네트워크 볼륨을
미리 만들어두는 방식)는 이 프로젝트에서 쓰지 않습니다.** 대신 `runpod_connect.py`가
명령 한 줄에 다음을 전부 자동으로 처리합니다:

```
python main.py --methods awq gptq fp8   (--skip-runpod을 안 붙이면 이 경로로 감)
        │
        ▼
1. RunPod API로 GPU Pod 하나를 즉석에서 생성 (기본값: A100 80GB, config.py에서 설정)
2. Pod이 뜰 때까지 대기 → SSH로 접속
3. 이 프로젝트 코드 + pyproject.toml/poetry.lock을 Pod에 업로드
4. Pod 안에서 Poetry 설치 → poetry install (로컬과 똑같은 의존성 재현)
5. poetry run python main.py --skip-runpod --methods awq gptq fp8 실행
6. 결과(quantized_models/)를 내 컴퓨터로 다운로드
7. Pod 자동 종료 (과금 중단)
```

즉 **"Serverless를 새로 만들어야 하나?" 같은 걱정은 필요 없습니다** — RunPod 콘솔에서
아무것도 수동으로 만들 필요 없이, 아래 두 가지만 준비하면 됩니다.

### 준비물 (딱 두 가지)

1. **RunPod API 키**: [runpod.io](https://runpod.io) 가입 → Settings → API Keys → 발급 → `.env`의 `RUNPOD_API_KEY`에 붙여넣기
2. **SSH 키**: 로컬에 `~/.ssh/id_rsa`(공개키 `~/.ssh/id_rsa.pub`)가 없다면 `ssh-keygen -t rsa` 로 생성하고, RunPod 콘솔의 **Settings → SSH Public Keys**에 공개키(`id_rsa.pub`) 내용을 등록

이게 전부입니다. GPU 타입/디스크 크기는 이미 `config.py`(`RunPodConfig`)에 기본값(A100 80GB, 디스크 100GB, 볼륨 200GB)이 들어 있고, 필요하면 `.env`의 `RUNPOD_GPU_TYPE_ID`/`RUNPOD_DISK_GB`/`RUNPOD_VOLUME_GB`로 바꿀 수 있습니다.

### 실행

```bash
# 양자화를 RunPod에서 실행 (--skip-runpod을 빼면 자동으로 Pod 생성)
poetry run python main.py --methods awq gptq fp8 int8_w8a8

# 실행 로그에 Pod 생성/SSH 접속/poetry install/실행 과정이 그대로 출력됩니다.
# 다 끝나면 로컬 quantized_models/ 에 결과가 내려와 있고 Pod은 자동으로 종료됩니다.
```

### RunPod에서 서버로 띄워두기 (예: 32B급 모델)

`--serve-remote`는 위와 똑같이 Pod을 만들지만, 끝에 vLLM 서버를 계속 띄워둔 채로 대기합니다
(로컬에서 `docker compose up serve`를 켜두는 것과 같은 느낌 — Ctrl+C 전까지는 안 꺼집니다):

```bash
poetry run python main.py --serve-remote awq
```

실행하면 로그에 이렇게 뜹니다:
```
vLLM OpenAI 호환 API가 곧 http://<IP>:<PORT> 에서 서빙됩니다.
```
그 주소로 표준 OpenAI 호환 요청(`/v1/completions`)을 보내면 됩니다. 다 쓰면 로컬 터미널에서
Ctrl+C — Pod은 `with RunPodSession()` 컨텍스트가 끝나며 자동 종료(과금 중단)됩니다.

> **주의**: RunPod Pod은 켜져 있는 동안 계속 과금됩니다. `--serve-remote`로 띄운 서버는
> 다 쓰면 반드시 Ctrl+C로 종료하세요 — 실수로 켜둔 채 방치하면 비용이 계속 나갑니다.

---

## 더 큰 모델로 전환하기

기본은 `MLP-KTLim/llama-3-Korean-Bllossom-8B`(8B)입니다. 더 큰 모델(예:
**LGAI-EXAONE/EXAONE-3.5-32B-Instruct**)로 실험하려면 코드를 고칠 필요 없이 `MODEL_ID`
환경변수만 바꾸면 됩니다 — `config.py`의 `ModelConfig.model_id`가 이 값을 읽습니다.

```bash
# 32B는 FP16 기준 ~64GB라 로컬 8GB로는 절대 불가 — RunPod 경로(--skip-runpod 없이)로 실행
MODEL_ID="LGAI-EXAONE/EXAONE-3.5-32B-Instruct" \
RUNPOD_DISK_GB=250 RUNPOD_VOLUME_GB=400 \
poetry run python main.py --methods awq gptq fp8 int8_w8a8
```

디스크/볼륨을 늘린 이유: FP16 원본(~64GB) + 여러 양자화 방식의 결과물(각 18~35GB)을
동시에 담아야 해서 8B 기본값(100/200GB)보다 여유가 필요합니다. 한 번에 방식을 다 돌리지
않고 하나씩(`--methods awq`) 나눠 돌리면 기본값으로도 충분합니다.

양자화가 끝나면 서빙도 동일합니다:
```bash
MODEL_ID="LGAI-EXAONE/EXAONE-3.5-32B-Instruct" poetry run python main.py --serve-remote awq
```

---

## Poetry 가상환경 관리

Poetry 가상환경을 어디에 둘지는 두 가지 방식이 있고, 둘 다 **명령어 사용법 자체는 동일합니다**
(`cd`로 프로젝트 폴더에 들어가서 `poetry install`/`poetry run ...`만 하면 됨 — "중앙 저장소로
가서 활성화"하는 별도 절차는 없습니다. Poetry가 현재 폴더의 `pyproject.toml`을 보고 알아서
맞는 가상환경을 찾아 씁니다).

### 방식 A — 프로젝트 내부 `.venv` (이 프로젝트는 이 방식 권장)

```bash
cd ~/Quantization_vLLM
poetry config virtualenvs.in-project true --local   # 이 프로젝트에만 적용, poetry.toml에 기록됨
poetry install --no-root
```
→ `~/Quantization_vLLM/.venv/`가 생성됩니다. 의존성이 꼬이면 `rm -rf .venv && poetry install`로
완전히 밀고 재설치하면 됩니다. torch/vllm/gptqmodel처럼 버전 충돌이 잦은 스택에는 이 방식이
사고 대응이 쉽습니다.

### 방식 B — 중앙 집중 (Poetry 기본값)

```bash
cd ~/Quantization_vLLM        # 어떤 프로젝트든 항상 그 프로젝트 폴더에서 실행
poetry install --no-root      # 가상환경이 ~/.cache/pypoetry/virtualenvs/ 에 생성됨
poetry run python main.py --skip-runpod --methods awq
```
여러 프로젝트를 오간다면 각 프로젝트 폴더에 `.venv`가 흩어지지 않고 한 곳(`~/.cache/pypoetry/virtualenvs/`)에 모여서 "지금 이 컴퓨터에 어떤 가상환경들이 있나"를 한눈에 보기는 편합니다:
```bash
poetry env list --full-path     # 전체 가상환경 목록 (경로 포함)
poetry env info --path          # 현재 프로젝트 폴더에 대응하는 가상환경 경로만
```
직접 활성화하고 싶다면(보통은 필요 없고 `poetry run`이면 충분합니다):
```bash
source "$(poetry env info --path)/bin/activate"
```

**정리**: 이 프로젝트 하나만 깊게 판다 → 방식 A. 여러 프로젝트를 자주 오간다 → 방식 B가
관리는 편하지만, 디스크 사용량 차이는 거의 없습니다(패키지 다운로드 자체는 `~/.cache/pip`
공용 캐시를 재사용하므로 어느 쪽이든 중복 다운로드는 안 일어납니다).

---

## 파일 구조

```
Quantization_vLLM/
├── pyproject.toml          # Poetry 의존성 관리 (CUDA torch 소스 포함, psutil 포함)
├── poetry.lock              # 고정된 의존성 버전 (git commit 권장)
├── .env                     # 실제 API 키 (git에 절대 커밋 금지)
├── .env.example             # 환경 변수 템플릿
├── config.py                 # 모델/RunPod/양자화 설정
│                            #   - MODEL_ID/RUNPOD_GPU_TYPE_ID/RUNPOD_DISK_GB 등 env override
│                            #   - LOCAL_MODE: calibration_samples/sequence_length 자동 축소
├── main.py                  # 진입점 (양자화 + 로컬/원격 서빙 오케스트레이터)
├── runpod_connect.py        # RunPod Pod 생성/SSH/Poetry 설치 관리 (Docker 이미지 불필요)
├── quantize/
│   ├── base.py              #   - ATTN_IMPL: flash_attn 감지 → FA2 또는 SDPA 자동 선택
│   │                        #   - check_memory_preflight(): 양자화 전 VRAM/RAM 사전 점검
│   ├── awq.py                #  - autoawq 기반 (llmcompressor AWQModifier는 transformers 충돌로 보류)
│   ├── gptq.py
│   ├── bnb.py
│   ├── fp8.py
│   ├── int8_w8a8.py
│   ├── aqlm.py
│   ├── squeezellm.py
│   ├── moe_fp8.py            #  - MoE(Mixtral 등) FP8 — RunPod 전용
│   ├── gpt_oss.py            #  - gpt-oss-20b, 재양자화 없이 서빙만
│   └── experiments/
│       └── gptq_calib_experiment.py
├── serve/
│   ├── vllm_server.py        #  - vLLM 추론 서버 + OpenAI API 래퍼 (로컬)
│   └── runpod_client.py      #  - RunPod Pod에서 띄운 서버 호출용 클라이언트
├── eval/
│   └── perplexity.py         #  - Perplexity 벤치마크 (subprocess 격리)
└── quantized_models/         # 양자화 결과 저장 (자동 생성, git 제외)
```

---

## 트러블슈팅

### GPU를 인식하지 못할 때

```bash
nvidia-smi                          # 드라이버가 GPU를 보는지 확인
poetry run python -c "import torch; print(torch.cuda.is_available())"
```

### OOM 발생 시

```bash
free -h                                              # 1. WSL2 메모리 확인 (~9.8GB total인지)
LOCAL_MODE=1 poetry run python main.py --skip-runpod --methods awq   # 2. 캘리브레이션 축소
```

### `poetry.lock` 충돌 시

```bash
poetry lock --no-update
# 또는 완전 재해석
rm poetry.lock
poetry lock
```

### 의존성이 완전히 꼬였을 때

```bash
rm -rf .venv   # in-project 방식일 때
poetry install --no-root --without gptq
# 이후 gptqmodel 재설치 (빠른 시작 3단계 참고)
```

### GPTQ HF_TOKEN 오류

GPTQModel은 `HF_TOKEN` 환경변수를 자동으로 인식합니다. `.env` 파일에 `HF_TOKEN`이 올바르게 설정되어 있는지 확인하세요. `token=` 인자를 직접 전달하면 모델 `__init__()` 충돌이 발생합니다 (이미 코드에서 제거됨).

---

## 메서드별 설정 변경

`config.py`에서 모델, 양자화 파라미터를 수정하거나 환경변수로 오버라이드합니다:

```bash
# 모델 변경 (env override — 코드 수정 없이)
MODEL_ID="meta-llama/Meta-Llama-3-8B" poetry run python main.py --skip-runpod --methods awq
```

```python
# 코드로 직접 바꾸고 싶다면 config.py에서
quant_config = QuantizationConfig(awq_bits=3)   # AWQ 비트 수 변경 (4-bit → 3-bit)
quant_config = QuantizationConfig(calibration_samples=256, sequence_length=1024)
```
