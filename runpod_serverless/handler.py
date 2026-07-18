"""
RunPod Serverless 워커 핸들러 — 양자화된 vLLM 모델을 서빙한다.
iwp-serverless/runpod_serverless/handler.py와 동일한 컨벤션(전역 캐시, task 기반 라우팅,
runpod.serverless.start)을 따른다.

모델 가중치는 이미지에 굽지 않는다. AWQ/GPTQ(~5GB)는 굽는 것도 가능하지만, 13B~34B급
모델은 이미지가 수십 GB로 커져 cold start/재빌드가 느려지므로, RunPod Network Volume을
/runpod-volume에 마운트해 그 경로에서 읽는 방식을 기본으로 한다.

환경변수:
  MODEL_PATH       vLLM에 넘길 모델 경로 (network volume 아래, 예: /runpod-volume/models/..._awq)
  QUANTIZATION     vLLM quantization 인자 (awq | gptq | fp8 | compressed-tensors | bitsandbytes | aqlm)
  DTYPE            vLLM dtype 인자 (기본 auto)
  LOAD_FORMAT      vLLM load_format (bitsandbytes 방식일 때만 필요)
  GPU_MEM_UTIL     gpu_memory_utilization (기본 0.90)
  MAX_MODEL_LEN    vLLM max_model_len (긴 컨텍스트 모델에서 VRAM 제한 시 사용)

요청 형식 (RunPod: {"input": {...}}):
  {"task": "generate", "prompts": ["..."], "max_tokens": 256, "temperature": 0.7, "top_p": 0.9}
  {"task": "chat", "messages": [{"role": "user", "content": "..."}], "max_tokens": 256}

응답 형식:
  {"outputs": ["생성된 텍스트", ...]}
"""
import os

import runpod

MODEL_PATH = os.environ["MODEL_PATH"]  # 필수 — 누락 시 cold start에서 바로 실패시켜 오설정을 조기 발견
QUANTIZATION = os.environ.get("QUANTIZATION", "")
DTYPE = os.environ.get("DTYPE", "auto")
LOAD_FORMAT = os.environ.get("LOAD_FORMAT", "")
GPU_MEM_UTIL = float(os.environ.get("GPU_MEM_UTIL", "0.90"))
MAX_MODEL_LEN = os.environ.get("MAX_MODEL_LEN")

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        from vllm import LLM

        kwargs = {"model": MODEL_PATH, "dtype": DTYPE, "trust_remote_code": True,
                  "gpu_memory_utilization": GPU_MEM_UTIL}
        if QUANTIZATION:
            kwargs["quantization"] = QUANTIZATION
        if LOAD_FORMAT:
            kwargs["load_format"] = LOAD_FORMAT
        if MAX_MODEL_LEN:
            kwargs["max_model_len"] = int(MAX_MODEL_LEN)

        print(f"[cold start] Loading vLLM model: {kwargs}")
        _llm = LLM(**kwargs)
        print("[cold start] Model loaded.")
    return _llm


def _generate(prompts, max_tokens, temperature, top_p):
    from vllm import SamplingParams

    llm = _get_llm()
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    outputs = llm.generate(prompts, sampling_params)
    return [o.outputs[0].text for o in outputs]


def handler(event):
    inp = event.get("input", {}) or {}
    task = inp.get("task", "generate")
    max_tokens = inp.get("max_tokens", 256)
    temperature = inp.get("temperature", 0.7)
    top_p = inp.get("top_p", 0.9)

    if task == "generate":
        prompts = inp.get("prompts") or []
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            return {"outputs": []}
        return {"outputs": _generate(prompts, max_tokens, temperature, top_p)}

    if task == "chat":
        messages = inp.get("messages") or []
        if not messages:
            return {"outputs": []}
        llm = _get_llm()
        tokenizer = llm.get_tokenizer()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {"outputs": _generate([prompt], max_tokens, temperature, top_p)}

    return {"error": f"unknown task: {task}"}


runpod.serverless.start({"handler": handler})
