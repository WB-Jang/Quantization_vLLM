"""
RunPod Serverless 클라이언트 — runpod_serverless/handler.py가 서빙하는 엔드포인트를 호출한다.
Integrated-Work-Platform/src/runpod_client.py와 동일한 패턴(runsync + /status 폴링)을 따른다.

필요 환경변수: RUNPOD_ENDPOINT_ID, RUNPOD_API_KEY
"""
import os
import time

import requests


def _endpoint_id() -> str:
    return os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()


def _api_key() -> str:
    return os.environ.get("RUNPOD_API_KEY", "").strip()


def serverless_enabled() -> bool:
    return bool(_endpoint_id() and _api_key())


def _base_url() -> str:
    return f"https://api.runpod.ai/v2/{_endpoint_id()}"


def _headers() -> dict:
    return {"Authorization": f"Bearer {_api_key()}"}


def _call(payload: dict, timeout: int = 300) -> dict:
    """RunPod 엔드포인트 호출. COMPLETED 시 output(dict) 반환.

    LLM 생성은 임베딩/리랭크보다 느릴 수 있어(특히 cold start) 기본 timeout을 300s로 둔다.
    """
    base = _base_url()
    headers = _headers()

    r = requests.post(f"{base}/runsync", json={"input": payload}, headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    status = data.get("status")

    if status == "COMPLETED":
        return data.get("output", {})

    job_id = data.get("id")
    if status in ("IN_QUEUE", "IN_PROGRESS") and job_id:
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(2)
            s = requests.get(f"{base}/status/{job_id}", headers=headers, timeout=30).json()
            st = s.get("status")
            if st == "COMPLETED":
                return s.get("output", {})
            if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RuntimeError(f"RunPod job {st}: {s}")
        raise TimeoutError("RunPod job polling timed out")

    raise RuntimeError(f"RunPod unexpected response: {data}")


def generate(prompts: list[str], max_tokens: int = 256, temperature: float = 0.7,
             top_p: float = 0.9, timeout: int = 300) -> list[str]:
    out = _call(
        {"task": "generate", "prompts": prompts, "max_tokens": max_tokens,
         "temperature": temperature, "top_p": top_p},
        timeout=timeout,
    )
    return out.get("outputs", [])


def chat(messages: list[dict], max_tokens: int = 256, temperature: float = 0.7,
         top_p: float = 0.9, timeout: int = 300) -> list[str]:
    out = _call(
        {"task": "chat", "messages": messages, "max_tokens": max_tokens,
         "temperature": temperature, "top_p": top_p},
        timeout=timeout,
    )
    return out.get("outputs", [])
