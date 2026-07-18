# RunPod 실행 계획 (더 큰 모델 / MoE)

> 이 문서는 세 차례에 걸쳐 갱신되었다: (1) RunPod Serverless(컨테이너 이미지)로 처음 설계 →
> (2) "Docker 말고 가볍게 Poetry로" 요청에 따라 `runpod_connect.py` Pod 방식(SSH + Poetry)으로
> 전환 → (3) 로컬 Docker(`Dockerfile`/`docker-compose.yml`)도 완전히 제거하고 로컬/RunPod
> 양쪽 모두 순수 Poetry로 통일. 지금은 **Docker가 프로젝트 어디에도 없다.**

## RunPod을 잘 모르는 분을 위한 배경 설명

RunPod에는 크게 두 가지 실행 방식이 있다:

- **Serverless**: 미리 컨테이너 이미지를 빌드해 등록해두고, "엔드포인트"를 만들어두면
  요청이 올 때만 워커가 뜨는 방식. 초기 설정(이미지 빌드/푸시, 엔드포인트 생성, 필요하면
  Network Volume 연결)이 필요하고, 짧은 요청을 자주 처리하는 서비스(예: 임베딩 API)에 맞다.
- **Pod**: 그냥 GPU 서버 한 대를 API로 켰다 끄는 방식. SSH로 접속해서 원하는 걸 실행하고,
  끝나면 끈다. 이 프로젝트가 쓰는 방식이 이거다.

**이 프로젝트는 Serverless를 전혀 쓰지 않는다.** `runpod_connect.py`가 명령 한 줄마다
Pod을 새로 만들고, 끝나면 자동으로 지운다 — 미리 만들어둘 엔드포인트도, Network Volume도
없다. (다른 프로젝트에서 봤던 "VRAM이 작은 Serverless"는 이것과 무관한 별개의 설정이다 —
이 저장소의 RunPod 연동은 처음부터 지금까지 항상 A100/H100 Pod을 기본값으로 쓴다.)

## 아키텍처

```
main.py --methods ...             (--skip-runpod 없이 실행하면 이 경로)
  └─ remote_run()  ─┐
main.py --serve-remote <method>   │
  └─ remote_serve() ┘
                     ▼
        RunPodSession (runpod_connect.py)
        1. create_pod(): RunPod API로 GPU Pod 생성 (기본 GPU: A100 80GB, config.py에서 설정)
        2. wait_for_ready() + connect_ssh(): Pod이 뜰 때까지 대기 후 SSH 접속
        3. _upload_project(): *.py + pyproject.toml + poetry.lock + .env 업로드
        4. install_poetry() + poetry_install(): Pod 안에서 Poetry 설치 → poetry install
           (로컬에서 검증한 것과 동일한 의존성 조합을 그대로 재현 — Docker 이미지 불필요)
        5. poetry run python main.py --skip-runpod [--methods ... | --serve ...]
        6. (quantize만) 결과를 quantized_models.tar.gz로 로컬에 내려받음
        7. Pod 자동 종료 (with RunPodSession() 블록이 끝나면 __exit__에서 terminate_pod())
```

준비물은 `RUNPOD_API_KEY`(.env)와 SSH 키(`~/.ssh/id_rsa`, RunPod 콘솔에 공개키 등록) 두 개뿐이다.
GPU 종류/디스크 크기는 `config.py`(`RunPodConfig`)에 기본값이 있고 `.env`의
`RUNPOD_GPU_TYPE_ID`/`RUNPOD_DISK_GB`/`RUNPOD_VOLUME_GB`로 바꿀 수 있다.
초심자용 단계별 가이드는 [`SETUP.md`의 "RunPod 원격 실행" 절](../SETUP.md#runpod-원격-실행-초심자용) 참고.

## 사용법

```bash
# 양자화를 RunPod A100에서 실행 (Pod 자동 생성 → poetry install → 실행 → 결과 다운로드 → 종료)
python main.py --methods moe_fp8

# EXAONE-3.5-32B-Instruct를 RunPod에서 양자화 (MODEL_ID 오버라이드 + 디스크 여유 확보)
MODEL_ID="LGAI-EXAONE/EXAONE-3.5-32B-Instruct" \
RUNPOD_DISK_GB=250 RUNPOD_VOLUME_GB=400 \
python main.py --methods awq gptq fp8 int8_w8a8

# gpt-oss-20b를 RunPod에서 서빙 — 이 프로젝트가 고정한 vllm/transformers보다 최신이 필요하므로
# --remote-extra-pip으로 lock 파일을 건드리지 않고 이번 세션만 상향 설치
python main.py --serve-remote gpt_oss --remote-extra-pip "vllm>=0.10 transformers>=4.55"

# 서버가 뜨면 로그에 출력된 host/port로 호출
RUNPOD_POD_HOST=<ip> RUNPOD_POD_PORT=<port> python -c \
  "from serve.runpod_client import generate; print(generate('안녕하세요'))"
```

## "더 큰 모델" 후보: LGAI-EXAONE/EXAONE-3.5-32B-Instruct

기존에 검토했던 gpt-oss-20b(MoE, 사전 MXFP4 양자화) 대신, **더 큰 dense 모델** 실험은
**EXAONE-3.5-32B-Instruct**로 진행한다. LG가 2.4B/7.8B/32B 세 크기로 공개한 한국어 특화
dense 계열이라:

- **재양자화가 실제로 가능하다** — dense 아키텍처(진짜 `nn.Linear`)라 코드 수정 없이
  `MODEL_ID` 환경변수만 바꿔서 기존 AWQ/GPTQ/FP8/INT8/BnB 파이프라인에 그대로 태울 수 있다.
- **스케일링 비교가 가능하다** — 같은 계열의 7.8B와 비교해 "모델이 커지면 방법론별 PPL
  순위가 그대로 유지되는가"(README 항목 1)를 같은 아키텍처 안에서 검증할 수 있다.

### RAM/VRAM

| 항목 | 수치 |
| --- | --- |
| 총 파라미터 | 32B, dense |
| FP16 원본 | ~64GB |
| 캘리브레이션(양자화 단계) | 단일 A100/H100 80GB로 충분 (오프로딩 없이) |
| 4bit(AWQ/GPTQ) 서빙 VRAM | ~18~20GB |
| INT8/FP8 서빙 VRAM | ~35~38GB |
| 로컬 RTX 4060 8GB | 불가 (양자화도 서빙도) — 양자화는 RunPod, 서빙도 최소 24GB급 GPU 필요 |
| 권장 디스크/볼륨 | `RUNPOD_DISK_GB=250 RUNPOD_VOLUME_GB=400` (FP16 원본 + 여러 방식 결과물을 동시에 담을 경우) |

70B급(Mixtral 47B/70B dense 등)과 달리 32B는 멀티 GPU나 CPU 오프로딩 없이 단일 A100 80GB
Pod에서 캘리브레이션이 끝난다 — 이번 프로젝트의 RunPod 설정(`gpu_count=1`)을 바꿀 필요가 없다.

## gpt-oss-20b — 별도로 남겨둔 사례 (재양자화 대상 아님)

gpt-oss-20b(20.9B total / 3.6B active, MoE)는 "더 큰 모델"의 주력 후보에서는 빠졌지만,
**우리 파이프라인이 손댈 수 없는 모델을 그대로 서빙하는 사례**로 여전히 유효하다
(`quantize/gpt_oss.py`).

**왜 재양자화가 안 되는가:**
1. OpenAI가 배포 시점에 이미 **MXFP4(4.25bit)로 사전 양자화**해서 공개했다.
2. 더 결정적으로, transformers의 `GptOssTopKRouter`/전문가(expert) 구현은 **nn.Linear가
   아니라 배치된 `nn.Parameter` + `F.linear` 커스텀 연산**이다. 이 프로젝트의
   AWQ/GPTQ/FP8/INT8 파이프라인은 전부 `targets="Linear"`로 nn.Linear 서브모듈을 스캔하는
   llmcompressor 레시피이므로, gpt-oss의 라우터/전문가 가중치는 애초에 스캔 대상에 잡히지
   않는다 (Mixtral처럼 전문가가 진짜 nn.Linear인 아키텍처와는 다르다 — `quantize/moe_fp8.py`의
   Mixtral 경로가 그 사례).

그래서 `GptOssQuantizer`는 토크나이저만 캐시하고, vLLM이 체크포인트의 `quantization_config`
(mxfp4)를 자동 인식해 그대로 서빙하도록 모델 ID를 넘긴다. 네이티브 MXFP4 기준 VRAM ~16GB —
Mixtral-8x7B(~94GB FP16)보다 훨씬 가볍다.

### 버전 호환성 주의 (gpt-oss 전용)

이 저장소의 `pyproject.toml`은 `vllm>=0.8.0,<0.9.0` / `transformers>=4.51.1,<4.52.0`으로
고정되어 있다(GPTQ/BnB/FP8/INT8/EXAONE-32B가 검증된 조합). gpt-oss 지원(GptOssForCausalLM,
mxfp4 커널)은 훨씬 최신 버전에서 추가되었으므로, **로컬 pyproject.toml/poetry.lock은 건드리지
않고** RunPod Pod 세션에서만 `--remote-extra-pip`으로 임시 업그레이드한다. gpt-oss 서빙 전용
Pod에서 다른 방식을 같이 돌리지 않는 것을 권장한다.

## 남은 결정 필요 사항

1. `--remote-extra-pip`에 정확히 어떤 vllm/transformers 버전을 넣을지는 실행 시점의
   최신 안정 버전으로 사용자가 직접 확인 후 지정 (버전은 빠르게 바뀌므로 고정하지 않음).
2. RunPod 계정 생성/과금이 걸린 실제 Pod 실행은 사용자가 `RUNPOD_API_KEY`를 `.env`에
   설정한 뒤 위 명령으로 직접 진행.
