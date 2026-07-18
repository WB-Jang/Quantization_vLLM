# Quantization-vLLM 환경 설정 및 사용 가이드

Docker + docker-compose + Poetry를 사용해 GPU 가상환경과 이미지를 관리합니다.

---

## 목차

1. [사전 요구사항](#사전-요구사항)
2. [WSL2 메모리 설정 (필수)](#wsl2-메모리-설정-필수)
3. [빠른 시작](#빠른-시작)
4. [환경 변수 설정](#환경-변수-설정)
5. [Docker 이미지 빌드](#docker-이미지-빌드)
6. [양자화 실행](#양자화-실행)
7. [로컬 GPU 최적화 (LOCAL_MODE)](#로컬-gpu-최적화-local_mode)
8. [Flash Attention 2 자동 적용](#flash-attention-2-자동-적용)
9. [vLLM 서빙](#vllm-서빙)
10. [벤치마크 실행](#벤치마크-실행)
11. [RunPod 원격 실행](#runpod-원격-실행)
12. [로컬 개발 환경 (Poetry 직접 사용)](#로컬-개발-환경)
13. [파일 구조](#파일-구조)
14. [트러블슈팅](#트러블슈팅)

---

## 사전 요구사항

| 필수 소프트웨어 | 확인 방법 |
|---|---|
| Docker Engine 24+ | `docker --version` |
| Docker Compose v2 | `docker compose version` |
| NVIDIA Container Toolkit | `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` |
| Poetry 1.8+ (로컬 개발 시) | `poetry --version` |

**NVIDIA Container Toolkit 설치 (미설치 시):**
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## WSL2 메모리 설정 (필수)

**Llama 3 8B 모델(FP16 약 16GB)을 로컬에서 양자화하려면 WSL2 기본 RAM(5.6GB)으로는 OOM이 발생합니다.**
아래 설정을 적용해 WSL2에 충분한 메모리를 할당하세요.

### 설정 방법

Windows 호스트에서 `C:\Users\<사용자명>\.wslconfig` 파일을 생성(또는 수정):

```ini
[wsl2]
memory=10GB
swap=4GB
```

적용:
```powershell
# PowerShell (관리자 권한 불필요)
wsl --shutdown
# 이후 WSL2 터미널을 다시 열면 적용됨
```

적용 확인:
```bash
# WSL2 내에서
free -h
# Mem 행의 total이 ~9.8GB로 표시되면 성공
```

### 메모리 요구 사항 요약

| 구성 | 최소 RAM | 권장 RAM |
|---|---|---|
| BitsAndBytes | 4GB | 6GB |
| FP8 / INT8 W8A8 | 8GB | 10GB |
| AWQ / GPTQ | 8GB | 10GB |
| AQLM | 로컬 불가 | A100 80GB |

> **참고:** `docker-compose.yml`의 `shm_size: "4gb"`는 WSL2 RAM이 10GB일 때 안전하게 설정된 값입니다.
> WSL2 RAM을 증설하지 않으면 공유 메모리 할당이 silently capped되어 CUDA 텐서 연산이 실패할 수 있습니다.

---

## 빠른 시작

```bash
# 1. 환경 변수 파일 준비
cp .env.example .env
# .env 파일을 열어 HF_TOKEN과 RUNPOD_API_KEY를 실제 값으로 수정

# 2. 이미지 빌드 (첫 빌드는 30~60분 소요 — CUDA 확장 컴파일 포함)
docker compose build

# 3. AWQ + GPTQ + FP8 양자화 실행 (로컬 GPU)
docker compose up quantize

# 4. 양자화 완료 후 vLLM API 서버 실행
docker compose up serve
```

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
| `METHODS` | 양자화 메서드 목록 (공백 구분) | `awq gptq fp8` |
| `METHOD` | 서빙할 메서드 | `awq` |
| `SERVE_PORT` | API 서버 포트 | `8000` |
| `LOCAL_MODE` | 로컬 소형 GPU용 경량 캘리브레이션 (`1`/`0`) | `0` |
| `LOCAL_CALIB_SAMPLES` | LOCAL_MODE 시 캘리브레이션 샘플 수 | `128` |
| `LOCAL_SEQ_LEN` | LOCAL_MODE 시 시퀀스 길이 | `512` |

---

## Docker 이미지 빌드

```bash
# 전체 빌드
docker compose build

# 캐시 없이 새로 빌드
docker compose build --no-cache

# 빌드 로그 상세 출력
docker compose build --progress=plain
```

> **참고:** 첫 빌드는 CUDA 확장(AWQ, GPTQ, BitsAndBytes 등) 컴파일로 인해 30~60분 소요됩니다.
> `pyproject.toml`/`poetry.lock`이 변경되지 않으면 이후 빌드는 레이어 캐시로 빠르게 완료됩니다.

### 빌드 전 이미지 정리 (디스크 절약)

Docker 빌드는 매번 수십 GB의 레이어와 캐시를 생성합니다. 재빌드 전에 이전 이미지와 캐시를 정리하세요:

```bash
# 기존 이미지 + 댕글링 레이어 + 빌드 캐시 정리
docker rmi quantization-vllm:latest
docker image prune -f
docker builder prune -f

# 전체 사용량 확인
docker system df
```

---

## 양자화 실행

### 기본 (AWQ + GPTQ + FP8)

```bash
docker compose up quantize
```

### 특정 메서드만 실행

```bash
# 환경 변수로 메서드 지정
METHODS="awq fp8" docker compose up quantize

# 또는 .env 파일에 METHODS=awq fp8 로 설정 후 실행
docker compose up quantize
```

### 지원하는 양자화 메서드

| 메서드 | 설명 | 로컬 가능 여부 |
|---|---|---|
| `bnb` | BitsAndBytes (NF4/FP4) — 캘리브레이션 불필요 | ✅ 항상 |
| `awq` | Activation-aware Weight Quantization (4-bit) | ✅ LOCAL_MODE=1 |
| `gptq` | GPTQ (4-bit, calibration 기반) | ✅ LOCAL_MODE=1 |
| `fp8` | FP8 Dynamic quantization (llmcompressor) | ✅ LOCAL_MODE=1 |
| `int8_w8a8` | INT8 Weight+Activation (SmoothQuant) | ✅ LOCAL_MODE=1 |
| `aqlm` | Additive Quantization — 코드북 최적화 | ❌ A100 80GB 필요 |
| `squeezellm` | SqueezeLLM (소스에서 별도 설치 필요) | — |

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

### 실행 방법

```bash
# 권장: LOCAL_MODE + 특정 메서드
LOCAL_MODE=1 METHODS="awq fp8" docker compose up quantize

# 또는 .env 파일에 LOCAL_MODE=1 추가 후
docker compose up quantize
```

> **AWQ는 이제 llmcompressor 기반**(`quantize/awq.py`, autoawq 대체)이라 FP8/INT8 W8A8과
> 동일하게 `device_map="auto"` + `max_memory`로 GPU/CPU 오프로딩을 자동 처리합니다.
> 별도의 `AWQ_DISK_OFFLOAD` 플래그는 더 이상 필요 없습니다 — WSL2 메모리가 부족하면
> `LOCAL_MODE=1`로 캘리브레이션 자체를 줄이는 것이 우선입니다.

---

## Flash Attention 2 자동 적용

`quantize/base.py`는 빌드 시 `flash_attn` 패키지 설치 여부를 자동 감지하고, 모든 양자화 메서드에 최적의 attention 구현을 자동 선택합니다:

```
flash_attn 설치됨 → flash_attention_2 (O(L) VRAM, +15~30% 속도)
flash_attn 미설치  → sdpa (PyTorch 2.0+ 내장, O(L) VRAM, 추가 설치 불필요)
```

**Flash Attention 2는 표준 attention과 수학적으로 동치**이므로 양자화 품질에 영향을 주지 않습니다 (tiled SRAM 연산으로 최종 출력값 동일, 부동소수점 순서 차이에 의한 1e-6 수준 오차는 무관).

적용 대상: `awq`, `gptq`, `fp8`, `int8_w8a8` — 모든 메서드에 공통 적용됩니다.

> **RTX 4060 (Ada Lovelace, SM 8.9)**: Flash Attention 2를 하드웨어 수준에서 완전 지원합니다.
> 단, `flash_attn`은 CUDA 컴파일 시간이 길어 현재 Dockerfile에서는 기본 설치에서 제외되고 SDPA를 사용합니다.

---

## vLLM 서빙

### API 서버 시작

```bash
# AWQ 모델 서빙 (기본)
docker compose up serve

# GPTQ 모델 서빙
METHOD=gptq docker compose up serve

# 포트 변경
SERVE_PORT=9000 docker compose up serve
```

### API 호출 예시

```bash
# 상태 확인
curl http://localhost:8000/health

# 모델 목록
curl http://localhost:8000/v1/models

# 텍스트 생성 (OpenAI 호환)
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

양자화 + 벤치마크를 한 번에 실행합니다:

```bash
# AWQ + GPTQ + FP8 양자화 후 각 메서드별 추론 성능 측정
docker compose up benchmark

# 특정 메서드만
METHODS="awq gptq" docker compose up benchmark
```

벤치마크 결과는 `quantization_report.json`으로 저장되며, 터미널에도 표로 출력됩니다.

---

## RunPod 원격 실행

RunPod A100 Pod을 자동으로 생성하고 원격에서 양자화를 실행합니다.
`.env`에 `RUNPOD_API_KEY`가 설정되어 있어야 합니다.

```bash
# 컨테이너 내부에서 직접 실행 (--skip-runpod 플래그 없음 → RunPod 자동 생성)
docker compose run --rm quantize \
  poetry run python main.py --methods awq gptq

# 특정 메서드만 RunPod에서 실행
docker compose run --rm quantize \
  poetry run python main.py --methods fp8 int8_w8a8
```

RunPod 실행 흐름 (Docker 이미지 빌드/푸시 없이 Poetry로 그 자리에서 설치):
1. `RUNPOD_API_KEY`로 A100 Pod 생성 + SSH 연결
2. 프로젝트 코드와 `pyproject.toml`/`poetry.lock`을 Pod에 업로드
3. Pod에서 Poetry 설치 → `poetry install` (로컬/Docker와 동일한 의존성 재현)
4. `poetry run python main.py --skip-runpod --methods ...` 실행
5. 결과(`quantized_models/`) 다운로드 후 Pod 자동 종료

### RunPod에서 상시 서빙 (예: gpt-oss-20b 같은 더 큰 모델)

`--serve-remote`는 위와 동일하게 Pod을 띄우되 종료 전에 vLLM 서버를 포그라운드로 실행합니다:

```bash
# gpt-oss-20b는 이 프로젝트의 고정 vllm/transformers 버전보다 최신이 필요 —
# poetry.lock을 건드리지 않고 이 세션에서만 상향 설치
python main.py --serve-remote gpt_oss --remote-extra-pip "vllm>=0.10 transformers>=4.55"
```

실행하면 로그에 `http://<host>:<port>` 형태로 접속 주소가 출력됩니다. `serve/runpod_client.py`로
호출하거나(`RUNPOD_POD_HOST`/`RUNPOD_POD_PORT` 환경변수 설정), 그냥 그 주소에 표준
OpenAI 호환 요청(`/v1/completions`, `/v1/chat/completions`)을 보내면 됩니다.
자세한 배경은 [`docs/runpod_plan.md`](docs/runpod_plan.md) 참고.

---

## 로컬 개발 환경

Docker 없이 Poetry로 직접 가상환경을 관리합니다.

### Poetry 설치

```bash
curl -sSL https://install.python-poetry.org | python3
```

### 가상환경 생성 및 의존성 설치

```bash
cd /home/eeariorie/AI_ML_DL/Projects/Quantization_vLLM

# 의존성 설치 (.venv/ 디렉토리에 생성됨)
poetry install --no-root

# 가상환경 활성화
poetry shell
```

### 로컬 실행

```bash
# 가상환경 내에서 실행
poetry run python main.py --skip-runpod --methods awq

# 또는 shell 활성화 후
poetry shell
python main.py --skip-runpod --methods awq
```

### 의존성 추가/제거

```bash
# 패키지 추가
poetry add <패키지명>

# 개발용 패키지 추가
poetry add --group dev <패키지명>

# 패키지 제거
poetry remove <패키지명>

# lock 파일만 업데이트 (실제 설치 없이)
poetry lock

# lock 파일 기반으로 재설치
poetry install --no-root
```

### lock 파일 생성 (첫 설정 시)

```bash
# poetry.lock 파일 생성 (의존성 버전 고정)
poetry lock

# 이후 docker build 시 lock 파일 자동 사용
docker compose build
```

---

## 파일 구조

```
Quantization_vLLM/
├── Dockerfile              # CUDA 12.4.1 + Python 3.11 + Poetry 이미지
│                           #   - gptqmodel: torch 설치 후 --no-build-isolation pip install
│                           #   - torchvision: torch의 CUDA 버전을 runtime 감지 후 매칭 설치
├── docker-compose.yml      # quantize / serve / benchmark 서비스 정의
│                           #   - shm_size: "4gb" (WSL2 안전값)
│                           #   - LOCAL_MODE 환경변수 passthrough
├── pyproject.toml          # Poetry 의존성 관리 (CUDA 토치 소스 포함, psutil 포함)
├── poetry.lock             # 고정된 의존성 버전 (git commit 권장)
├── .env                    # 실제 API 키 (git에 절대 커밋 금지)
├── .env.example            # 환경 변수 템플릿
├── .dockerignore           # Docker 빌드 컨텍스트 제외 목록
├── config.py               # 모델/RunPod/양자화 설정
│                           #   - LOCAL_MODE: calibration_samples/sequence_length 자동 축소
│                           #   - calibration_dataset: "Salesforce/wikitext" (네임스페이스 포함)
├── main.py                 # 진입점 (양자화 + 서빙 오케스트레이터)
├── runpod_connect.py       # RunPod Pod 생성 및 SSH 관리
├── quantize/               # 양자화 메서드별 구현
│   ├── base.py             #   - ATTN_IMPL: flash_attn 감지 → FA2 또는 SDPA 자동 선택
│   │                       #   - check_memory_preflight(): 양자화 전 VRAM/RAM 사전 점검
│   ├── awq.py              #   - calib_data 직접 주입, max_memory 설정, FA2/SDPA 적용
│   ├── gptq.py             #   - HF_TOKEN 환경변수 자동 처리, FA2/SDPA 적용
│   ├── bnb.py
│   ├── fp8.py              #   - FA2/SDPA 적용, preflight check
│   ├── int8_w8a8.py        #   - FA2/SDPA 적용, preflight check
│   ├── aqlm.py
│   └── squeezellm.py
├── serve/                  # vLLM 추론 서버
│   └── vllm_server.py
└── quantized_models/       # 양자화 결과 저장 (자동 생성, git 제외)
```

---

## 트러블슈팅

### GPU를 인식하지 못할 때

```bash
# NVIDIA Container Toolkit 동작 확인
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# docker compose GPU 확인
docker compose run --rm quantize nvidia-smi
```

### OOM (exit code 137) 발생 시

```bash
# 1. WSL2 메모리 증설 확인 (가장 중요)
free -h   # Mem total이 ~9.8GB인지 확인

# 2. LOCAL_MODE로 캘리브레이션 파라미터 축소
LOCAL_MODE=1 METHODS="awq" docker compose up quantize
```

### torchvision CUDA 버전 불일치

```
RuntimeError: operator torchvision::nms does not exist
```

Dockerfile은 torch 설치 후 CUDA 버전을 runtime에 감지해 매칭 torchvision을 자동 설치합니다. 이 오류가 발생하면 `--no-cache` 재빌드를 시도하세요:

```bash
docker compose build --no-cache
```

### `poetry.lock` 충돌 시

```bash
# lock 파일 재생성
poetry lock --no-update

# 또는 전체 재해석
rm poetry.lock
poetry lock
docker compose build --no-cache
```

### 빌드 중 CUDA 확장 컴파일 실패

```bash
# 빌드 로그 확인
docker compose build --progress=plain 2>&1 | tee build.log

# 메모리 부족 시 병렬 빌드 제한
MAX_JOBS=4 docker compose build
```

### vLLM 서버가 시작되지 않을 때

```bash
# 컨테이너 로그 확인
docker compose logs serve

# 직접 컨테이너에 접속해 디버깅
docker compose run --rm serve bash
poetry run python main.py --serve awq
```

### 포트 충돌

```bash
# 다른 포트로 서빙
SERVE_PORT=9000 docker compose up serve
```

### GPTQ HF_TOKEN 오류

GPTQModel은 `HF_TOKEN` 환경변수를 자동으로 인식합니다. `.env` 파일에 `HF_TOKEN`이 올바르게 설정되어 있는지 확인하세요. `token=` 인자를 직접 전달하면 모델 `__init__()` 충돌이 발생합니다 (이미 코드에서 제거됨).

---

## 메서드별 설정 변경

`config.py`에서 모델, 양자화 파라미터를 수정합니다:

```python
# 모델 변경
model_config = ModelConfig(model_id="meta-llama/Meta-Llama-3-8B")

# AWQ 비트 수 변경 (4-bit → 3-bit)
quant_config = QuantizationConfig(awq_bits=3)

# 캘리브레이션 파라미터 직접 지정 (LOCAL_MODE 없이)
quant_config = QuantizationConfig(calibration_samples=256, sequence_length=1024)
```

변경 후 이미지를 다시 빌드하지 않아도 됩니다 — `quantized_models/` 볼륨 마운트 덕분에 결과가 로컬에 저장됩니다. 단, `poetry.lock`이나 `pyproject.toml`을 수정하면 `docker compose build`가 필요합니다.
