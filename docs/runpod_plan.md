# RunPod 서빙 계획 (더 큰 모델 / MoE)

> 이 문서는 두 차례에 걸쳐 갱신되었다. 처음엔 RunPod Serverless(컨테이너 이미지 빌드/푸시)로
> 설계했지만, "Docker 말고 가볍게 Poetry로" 요청에 따라 **기존 `runpod_connect.py` Pod
> 방식(SSH + Poetry)으로 통일**했다. 이미지 빌드·푸시·풀 과정이 없어 RunPod 계정만 있으면
> 바로 실행할 수 있다.

## 아키텍처

```
main.py --methods ...             (로컬, --skip-runpod 없이 실행 시)
  └─ remote_run()  ─┐
main.py --serve-remote <method>   │
  └─ remote_serve() ┘
                     ▼
        RunPodSession (runpod_connect.py)
        1. create_pod() + wait_for_ready() + connect_ssh()
        2. _upload_project(): *.py + pyproject.toml + poetry.lock + .env 업로드
        3. install_poetry() + poetry_install(): 로컬/Docker와 동일한 의존성 재현
        4. poetry run python main.py --skip-runpod [--methods ... | --serve ...]
        5. (quantize만) 결과를 quantized_models.tar.gz로 내려받음
        6. Pod 자동 종료 (context manager __exit__)
```

로컬 Docker+Poetry 설정(`Dockerfile`, `docker-compose.yml`)은 그대로 둔다 — 이건 "로컬 8GB
GPU를 컨테이너로 재현 가능하게" 만드는 별개의 목적이라 이번 변경과 무관하다. 바뀐 것은
RunPod 쪽 실행 방식뿐이다: 예전엔 Pod에 접속해 `pip install vllm autoawq gptqmodel ...`을
낱개로 실행했는데, 이제는 프로젝트의 `pyproject.toml`/`poetry.lock`을 그대로 업로드해
`poetry install`로 설치한다 — 로컬에서 검증된 것과 동일한 조합이 RunPod에서도 재현된다.

## 사용법

```bash
# 양자화를 RunPod A100에서 실행 (Pod 자동 생성 → poetry install → 실행 → 결과 다운로드 → 종료)
python main.py --methods moe_fp8

# 20B 모델(gpt-oss)을 RunPod에서 서빙 — 이 프로젝트가 고정한 vllm/transformers보다
# 최신이 필요하므로 --remote-extra-pip으로 lock 파일을 건드리지 않고 이번 세션만 상향 설치
python main.py --serve-remote gpt_oss --remote-extra-pip "vllm>=0.10 transformers>=4.55"

# 서버가 뜨면 로그에 출력된 host/port로 호출
RUNPOD_POD_HOST=<ip> RUNPOD_POD_PORT=<port> python -c \
  "from serve.runpod_client import generate; print(generate('안녕하세요'))"
```

## 20B 후보: gpt-oss-20b

`README.md`의 "다른 조금 더 큰 모델" 실험 후보로 **openai/gpt-oss-20b**를 선택했다
(20.9B total / 3.6B active, MoE, 24 layers).

**중요한 특이사항 — 이 모델은 우리 양자화 파이프라인의 대상이 아니다:**

1. OpenAI가 배포 시점에 이미 **MXFP4(4.25bit)로 사전 양자화**해서 공개했다.
2. 더 결정적으로, transformers의 `GptOssTopKRouter`/전문가(expert) 구현은 **nn.Linear가
   아니라 배치된 `nn.Parameter` + `F.linear` 커스텀 연산**이다. 이 프로젝트의
   AWQ/GPTQ/FP8/INT8 파이프라인(`quantize/*.py`)은 전부 `targets="Linear"`로 nn.Linear
   서브모듈을 스캔하는 llmcompressor 레시피이므로, gpt-oss의 라우터/전문가 가중치는
   애초에 스캔 대상에 잡히지 않는다. (Mixtral처럼 전문가가 진짜 `nn.Linear`인 아키텍처와는
   다르다 — `quantize/moe_fp8.py`의 Mixtral 경로가 그 사례다.)

그래서 `quantize/gpt_oss.py`(`GptOssQuantizer`)는 **재양자화를 하지 않는다.** 토크나이저만
캐시하고, vLLM이 체크포인트의 `quantization_config`(mxfp4)를 자동 인식해 그대로 서빙하도록
모델 ID를 넘긴다 (`main.py --methods gpt_oss` 또는 `--serve gpt_oss` / `--serve-remote gpt_oss`).

### RAM/VRAM

| 항목 | 수치 |
| --- | --- |
| 총 파라미터 | 20.9B (활성 3.6B/토큰) |
| 네이티브 MXFP4 서빙 VRAM | ~16GB (OpenAI 공식 사양 — 단일 24GB급 GPU로 충분) |
| 로컬 RTX 4060 8GB | 불가 |
| 권장 RunPod GPU | A100 40GB 이상 (24GB급도 가능하나 여유 없음) |

Mixtral-8x7B(이전 문서에서 다루던 MoE 참고 모델, ~94GB FP16)에 비해 훨씬 가볍다 — gpt-oss가
"더 큰 모델"과 "MoE" 두 실험을 동시에 커버할 수 있는 이유이기도 하다. Mixtral 관련 RAM/VRAM
분석(양자화 캘리브레이션에 RAM 150GB+ 필요 등)은 `quantize/moe_fp8.py`(기본 대상, 우리
파이프라인으로 직접 재양자화하는 사례)에 여전히 적용된다.

### 버전 호환성 주의

이 저장소의 `pyproject.toml`은 `vllm>=0.8.0,<0.9.0` / `transformers>=4.51.1,<4.52.0`으로
고정되어 있다(GPTQ/BnB/FP8/INT8이 검증된 조합). gpt-oss 지원(GptOssForCausalLM, mxfp4 커널)은
훨씬 최신 버전에서 추가되었으므로, **로컬 pyproject.toml/poetry.lock은 건드리지 않고** RunPod
Pod 세션에서만 `--remote-extra-pip`으로 임시 업그레이드한다. 이 업그레이드가 GPTQ 등 다른
방식과 충돌할 수 있으니, gpt-oss 서빙 전용 Pod에서 다른 방식을 같이 돌리지 않는 것을 권장한다.

## 남은 결정 필요 사항

1. `--remote-extra-pip`에 정확히 어떤 vllm/transformers 버전을 넣을지는 실행 시점의
   최신 안정 버전으로 사용자가 직접 확인 후 지정 (버전은 빠르게 바뀌므로 고정하지 않음).
2. RunPod 계정 생성/과금이 걸린 실제 Pod 실행은 사용자가 `RUNPOD_API_KEY`를 `.env`에
   설정한 뒤 위 명령으로 직접 진행.
