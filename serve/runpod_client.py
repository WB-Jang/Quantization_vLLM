"""
RunPod Pod 기반 vLLM 서버 클라이언트.

main.py --serve-remote로 띄운 Pod은 RunPod Serverless가 아니라 그냥 vLLM의 OpenAI 호환
HTTP 서버를 Pod 위에서 돌리는 것이므로(docker-compose의 `serve` 서비스와 동일), 클라이언트도
runsync/status 폴링 없이 표준 OpenAI 호환 엔드포인트(/v1/completions, /v1/chat/completions)를
그냥 호출하면 된다.

호스트/포트 확인 방법 (둘 중 하나):
  1) RUNPOD_POD_HOST / RUNPOD_POD_PORT — main.py --serve-remote 실행 시 로그에 출력됨
  2) RUNPOD_POD_ID + RUNPOD_API_KEY — RunPod API로 현재 포트 매핑을 조회
"""
import os

import requests


def _resolve_base_url() -> str:
    host = os.environ.get("RUNPOD_POD_HOST", "").strip()
    port = os.environ.get("RUNPOD_POD_PORT", "").strip()
    if host and port:
        return f"http://{host}:{port}"

    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not (pod_id and api_key):
        raise RuntimeError(
            "RUNPOD_POD_HOST/RUNPOD_POD_PORT 또는 RUNPOD_POD_ID/RUNPOD_API_KEY 중 "
            "하나는 설정되어 있어야 합니다."
        )
    import runpod
    runpod.api_key = api_key
    pod = runpod.get_pod(pod_id)
    for entry in pod["runtime"]["ports"]:
        if entry.get("privatePort") == 8000:
            return f"http://{entry['ip']}:{entry['publicPort']}"
    raise RuntimeError(f"Pod {pod_id}에서 8000 포트를 찾을 수 없습니다.")


def generate(prompt: str, max_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9,
             model: str = "default", timeout: int = 120) -> str:
    base = _resolve_base_url()
    r = requests.post(
        f"{base}/v1/completions",
        json={"model": model, "prompt": prompt, "max_tokens": max_tokens,
              "temperature": temperature, "top_p": top_p},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["text"]


def chat(messages: list[dict], max_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9,
         model: str = "default", timeout: int = 120) -> str:
    base = _resolve_base_url()
    r = requests.post(
        f"{base}/v1/chat/completions",
        json={"model": model, "messages": messages, "max_tokens": max_tokens,
              "temperature": temperature, "top_p": top_p},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
