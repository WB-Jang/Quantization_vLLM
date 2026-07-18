# RunPod Serverless 서빙 계획 (더 큰 모델 / MoE)

기존 `runpod_connect.py`는 **Pod 기반**(SSH로 접속해 스크립트 실행 후 종료)이라 "양자화를
한 번 돌리는 배치 작업"에 적합하다. 이번에 추가한 `runpod_serverless/`는 사용자가
`iwp-serverless`/`Integrated-Work-Platform`에서 이미 쓰고 있는 **Serverless 워커 패턴**
(`handler.py` + `runpod.serverless.start`, `runsync` + `/status` 폴링 클라이언트)을 그대로
가져와 "양자화된 모델을 상시 서빙"하는 용도로 만든 것이다. 즉 역할 분담:

```
[양자화 1회 배치]                    [상시 서빙]
runpod_connect.py (Pod, A100/H100)  →  runpod_serverless/handler.py (Serverless)
  main.py --methods ... --skip-runpod=False       ↑ 이번에 추가한 부분
  결과물을 RunPod Network Volume에 저장  ─────────┘
```

## 이번에 추가한 파일

- `runpod_serverless/handler.py` — vLLM으로 양자화 모델을 로드하고 `generate`/`chat` task를 처리
- `runpod_serverless/Dockerfile` — `vllm/vllm-openai` 베이스, 모델은 이미지에 굽지 않고
  Network Volume(`/runpod-volume`)에서 읽음
- `serve/runpod_client.py` — `RUNPOD_ENDPOINT_ID`/`RUNPOD_API_KEY`로 엔드포인트 호출

이미지에 모델을 굽지 않은 이유: `iwp-serverless`의 BGE-M3/Reranker(각 ~1GB 이하)는
굽는 게 이득이지만, 이번 8B 모델도 AWQ 기준 ~5.4GB, 13B~34B급은 그 이상이라 양자화
방식(6종) × 모델 크기마다 이미지를 다시 빌드/푸시하면 비효율적이다. Network Volume에
모델을 올려두고 `MODEL_PATH` 환경변수만 바꾸면 같은 이미지를 재사용할 수 있다.

## 실제 배포까지 남은 수동 단계 (RunPod 계정/과금이 필요해 직접 실행은 보류)

1. `docker build -t <user>/quant-vllm-serverless -f runpod_serverless/Dockerfile .` 후 push
2. RunPod 콘솔에서 Network Volume 생성 → 양자화된 모델 디렉터리 업로드
   (또는 Pod에서 양자화 후 그 Pod에 볼륨을 붙여서 결과를 바로 볼륨에 저장)
3. Serverless 엔드포인트 생성: 이미지 지정, Network Volume 연결, 아래 환경변수 설정
   - `MODEL_PATH=/runpod-volume/<모델경로>`
   - `QUANTIZATION=awq|gptq|fp8|compressed-tensors|bitsandbytes|aqlm`
   - GPU 타입은 모델 크기별 권장값(아래 표) 참고
4. `RUNPOD_ENDPOINT_ID`, `RUNPOD_API_KEY`를 로컬 `.env`에 설정 후 `serve/runpod_client.py`로 호출 테스트

## RAM/VRAM 요구사항 — 더 큰 Dense 모델 (항목 3)

같은 파이프라인(AWQ/GPTQ/FP8/INT8/BnB)을 13B, 34B급으로 확장할 때 예상 요구치:

| 모델 크기 | FP16 가중치 | 양자화 단계(캘리브레이션) 권장 | 4bit(AWQ/GPTQ) 서빙 VRAM | INT8/FP8 서빙 VRAM | 권장 GPU |
| --- | --- | --- | --- | --- | --- |
| 13B | ~26 GB | VRAM 24GB+ 또는 CPU 오프로딩(RAM 32GB+) | ~8~9 GB | ~14~15 GB | A100 40GB(양자화), 서빙은 24GB급도 가능 |
| 34B | ~68 GB | VRAM 80GB(단일) 또는 멀티 GPU/오프로딩(RAM 100GB+) | ~19~20 GB | ~36~38 GB | 양자화: A100/H100 80GB, 서빙: 24GB~48GB급 |

- 양자화(캘리브레이션) 단계가 서빙보다 항상 더 많은 자원을 요구한다 — FP16 원본 전체를
  한 번은 메모리에 올려야 하기 때문. 지금 코드(`fp8.py`, `int8_w8a8.py`)처럼
  `device_map="auto"` + `max_memory` 오프로딩을 쓰면 VRAM이 모자라도 시스템 RAM으로
  받아낼 수 있지만, 34B는 CPU 오프로딩 시 **시스템 RAM 100GB 이상**을 권장한다
  (WSL2 기준이 아니라 RunPod Pod의 System RAM 옵션에서 확보).
- 어떤 모델을 쓸지는 정하지 않았다 — 한국어 계열로는 예를 들어 EXAONE(LG), SOLAR(Upstage),
  EEVE-Korean 등 10~11B급이 8GB 로컬보다 한 단계 위 벤치마크로 적당하고, 34B급은
  아직 한국어 특화 오픈 모델이 많지 않으니 base 모델 선택은 사용자 확인 후 진행 권장.

## RAM/VRAM 요구사항 — MoE (항목 4, 참고 모델: Mixtral-8x7B)

- Mixtral-8x7B는 활성 파라미터는 ~13B이지만, 8개 전문가를 모두 저장해야 하므로
  **전체 파라미터는 ~47B → FP16 기준 ~94GB**.
- 단일 GPU로는 A100/H100 80GB 한 장으로도 FP16 전체를 못 올린다 → 양자화(캘리브레이션)
  단계는 **CPU 오프로딩(시스템 RAM 150GB+) 또는 멀티 GPU(A100 80GB × 2)** 가 필요.
- 서빙(양자화 후, FP8/INT8 W8A8)은 ~47~50GB 수준 → A100/H100 80GB 한 장으로 가능.
- `quantize/moe_fp8.py`를 추가했다 (`main.py --methods moe_fp8 --skip-runpod`로 실행,
  `MOE_MODEL_ID` 환경변수로 모델 교체 가능). Dense 모델용 `check_memory_preflight()`는
  8B 기준 하드코딩이라 MoE에는 안 맞아 호출하지 않고, 대신 경고 로그만 출력하도록 했다.
- 캘리브레이션 시 라우터(게이트) 레이어는 양자화 대상에서 제외했다(`ignore` 목록에 추가) —
  라우터까지 양자화하면 라우팅 결정 자체가 흔들려 어떤 전문가가 선택되는지 바뀔 수 있다.
  Mixtral의 라우터 모듈명은 `block_sparse_moe.gate` (HF transformers 기준).
- llmcompressor(0.4+)는 Mixtral 등 지원 아키텍처에 한해 캘리브레이션 시 "모든 전문가가
  최소 1회 토큰을 보도록" 라우팅을 임시로 우회하는 보정을 `oneshot()` 내부에서 자동
  적용한다 — 별도 구현 불필요. 단 이 스크립트는 **RunPod A100/H100 Pod에서만
  실행 가능**하며 로컬 8GB에서는 시도하지 말 것.
- MoE 양자화 결과도 동일하게 `runpod_serverless/handler.py`(`QUANTIZATION=compressed-tensors`)로
  서빙 가능 — 서빙 자체는 Dense/MoE 구분 없이 같은 워커 코드를 재사용한다.

## 조사 중 발견한 이슈 — AutoAWQ 사용 중단(deprecated)

`requirements.txt`의 `autoawq`(`quantize/awq.py`가 이 패키지를 사용)는 2025년 5월에
**아카이브되어 더 이상 유지보수되지 않는다.** 공식 안내는 `vllm-project/llm-compressor`로의
이전을 권장한다. 지금 당장 8B 벤치마크가 깨지는 것은 아니지만(핀 고정된 버전으로는
동작), 13B~34B나 MoE처럼 **새로 AWQ를 도입하는 확장 작업에서는 autoawq 대신
llm-compressor의 AWQ modifier를 쓰는 것을 권장한다.** 기존 8B 결과를 재현/유지하는
목적이라면 지금 버전을 그대로 두어도 무방하다 — 이 부분은 별도로 결정이 필요해 이번
작업 범위에서는 코드를 바꾸지 않았다.

## 다음 결정이 필요한 사항 (사용자 확인 필요)

1. 13B~34B 후보 모델 어떤 것으로 할지 (한국어 특화 모델 우선순위 확인 필요)
2. RunPod Network Volume 생성/모델 업로드는 RunPod 콘솔 접근과 비용이 발생하는 작업이라
   직접 실행하지 않았다 — 준비된 Dockerfile/handler로 사용자가 직접 진행하거나,
   진행을 원하면 `RUNPOD_API_KEY`를 넘겨주면 이어서 자동화 가능
3. AutoAWQ → llm-compressor AWQ modifier로 교체할지 여부
