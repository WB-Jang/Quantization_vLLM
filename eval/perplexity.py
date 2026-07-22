#!/usr/bin/env python3
"""Perplexity evaluation: base FP16 vs. quantized variants on wikitext-2 test set."""

import gc
import json
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# config.py를 import하지 않는다: `python eval/perplexity.py`로 실행하면 sys.path[0]이
# eval/ 디렉터리가 되어(스크립트 자신의 위치) 프로젝트 루트의 config.py를 찾지 못한다.
# 대신 __file__ 기준 상대 경로 + 동일한 MODEL_ID 환경변수 규약을 그대로 따른다.
# 예전엔 Docker 컨테이너 경로(/app/quantized_models)가 하드코딩되어 있었는데, Docker를
# 없앤 뒤에는 그 경로가 존재하지 않아 전부 실패했다 — 이제는 프로젝트 루트 기준 상대 경로.
MODEL_ID = os.environ.get("MODEL_ID", "MLP-KTLim/llama-3-Korean-Bllossom-8B")
QUANT_DIR = Path(__file__).resolve().parent.parent / "quantized_models"
RESULT_PATH = QUANT_DIR / "perplexity_results.json"

# Sliding-window settings: 512 tokens/window, stride 256
# Total eval budget: 4096 tokens (fast but statistically sound)
EVAL_TOKENS = 4096
MAX_LEN = 512
STRIDE = 256


# ─── helpers ─────────────────────────────────────────────────────────────────

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def gpu_mem_used_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(0) / 1e9


def load_eval_tokens(tokenizer, n=EVAL_TOKENS, dataset="wikitext2"):
    from datasets import load_dataset
    if dataset == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(t for t in ds["text"] if t.strip())
    elif dataset == "korean_wiki":
        # wikimedia/wikipedia ko — streaming으로 필요한 만큼만 로드
        ds = load_dataset("wikimedia/wikipedia", "20231101.ko", split="train", streaming=True)
        chunks = []
        token_budget = n * 3          # 토큰:문자 비율 ~3 가정, 넉넉하게 확보
        char_count = 0
        for row in ds:
            t = row["text"].strip()
            if not t:
                continue
            chunks.append(t)
            char_count += len(t)
            if char_count >= token_budget:
                break
        text = "\n\n".join(chunks)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    return ids[:n]


def compute_perplexity(model, input_ids, max_len=MAX_LEN, stride=STRIDE):
    # Put inputs on the same device as the first parameter
    first_dev = next(model.parameters()).device
    seq_len = input_ids.size(0)
    nlls, prev_end = [], 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end
        chunk = input_ids[begin:end].unsqueeze(0).to(first_dev)
        labels = chunk.clone()
        labels[:, :-trg_len] = -100  # mask context tokens from loss

        with torch.no_grad():
            loss = model(chunk, labels=labels).loss
        nlls.append(loss.float().cpu())
        prev_end = end
        if end == seq_len:
            break

    return math.exp(torch.stack(nlls).mean().item())


# ─── per-model loaders ────────────────────────────────────────────────────────

def load_base():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory={0: "7GiB", "cpu": "10GiB"},
    )
    mdl.eval()
    return mdl, tok


def load_awq():
    import llmcompressor  # registers compressed-tensors handler in transformers  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = str(QUANT_DIR / "MLP-KTLim--llama-3-Korean-Bllossom-8B_awq")
    tok = AutoTokenizer.from_pretrained(path)
    # quantize/awq.py가 autoawq에서 llmcompressor(AWQModifier)로 바뀐 뒤로는 저장 포맷이
    # compressed-tensors다 — FP8/INT8와 동일하게 llmcompressor를 먼저 import해 핸들러를 등록해야 한다.
    mdl = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    mdl.eval()
    return mdl, tok


def load_gptq():
    from gptqmodel import GPTQModel
    from transformers import AutoTokenizer
    # gptq_calib_experiment.py 등으로 만든 별도 태그 출력을 평가할 때 경로를 덮어쓸 수 있게 함
    path = os.environ.get(
        "GPTQ_MODEL_PATH",
        str(QUANT_DIR / "MLP-KTLim--llama-3-Korean-Bllossom-8B_gptq"),
    )
    tok = AutoTokenizer.from_pretrained(path)
    # GPTQModel.load returns a model with standard HF forward interface
    mdl = GPTQModel.load(path, device="cuda:0")
    mdl.eval()
    return mdl, tok


def load_fp8():
    import llmcompressor  # registers compressed-tensors handler in transformers  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = str(QUANT_DIR / "MLP-KTLim--llama-3-Korean-Bllossom-8B_fp8")
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "7GiB", "cpu": "10GiB"},
    )
    mdl.eval()
    return mdl, tok


def load_int8():
    import llmcompressor  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = str(QUANT_DIR / "MLP-KTLim--llama-3-Korean-Bllossom-8B_int8_w8a8")
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "7GiB", "cpu": "10GiB"},
    )
    mdl.eval()
    return mdl, tok


def load_bnb():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=cfg,
        device_map="cuda",
    )
    mdl.eval()
    return mdl, tok


# ─── evaluation harness ───────────────────────────────────────────────────────

MODELS = [
    ("base_fp16",  "Base (FP16)",     "~16.0 GB",  load_base),
    ("awq_int4",   "AWQ INT4",        "~5.4 GB",   load_awq),
    ("gptq_int4",  "GPTQ INT4",       "~5.4 GB",   load_gptq),
    ("fp8",        "FP8 Dynamic",     "~8.5 GB",   load_fp8),
    ("int8_w8a8",  "INT8 W8A8",       "~8.5 GB",   load_int8),
    ("bnb_nf4",    "BnB NF4",         "~5.0 GB*",  load_bnb),
]

LOAD_FN_MAP = {key: fn for key, _, _, fn in MODELS}
DISK_SIZE_MAP = {key: sz for key, _, sz, _ in MODELS}
LABEL_MAP = {key: lbl for key, lbl, _, _ in MODELS}


def _subprocess_worker(key, dataset, eval_tokens, max_len, stride, queue):
    """Runs inside a spawned process — gets a fresh CUDA context."""
    load_fn = LOAD_FN_MAP[key]
    label = LABEL_MAP[key]
    disk_size = DISK_SIZE_MAP[key]

    free_gpu()
    vram_before = gpu_mem_used_gb()
    t_load = time.perf_counter()
    try:
        model, tokenizer = load_fn()
        load_s = round(time.perf_counter() - t_load, 1)
        vram_delta = round(gpu_mem_used_gb() - vram_before, 2)
        log.info("Loaded in %.1fs  |  VRAM used: +%.2f GB", load_s, vram_delta)

        input_ids = load_eval_tokens(tokenizer, n=eval_tokens, dataset=dataset)
        log.info("Eval tokens: %d  |  windows: %d  |  max_len=%d stride=%d",
                 input_ids.size(0), math.ceil(input_ids.size(0) / stride), max_len, stride)

        t_eval = time.perf_counter()
        ppl = compute_perplexity(model, input_ids, max_len=max_len, stride=stride)
        eval_s = round(time.perf_counter() - t_eval, 1)

        log.info("[%s] PPL=%.4f  eval=%.1fs", label, ppl, eval_s)
        result = {
            "status": "ok",
            "perplexity": round(ppl, 4),
            "disk_size": disk_size,
            "load_time_s": load_s,
            "eval_time_s": eval_s,
            "vram_delta_gb": vram_delta,
            "max_len": max_len,
            "stride": stride,
        }
    except Exception as exc:
        log.error("[%s] FAILED: %s", label, exc, exc_info=True)
        result = {"status": "error", "error": str(exc), "disk_size": disk_size}

    queue.put(result)


def run_eval(key, dataset="wikitext2", eval_tokens=EVAL_TOKENS, max_len=MAX_LEN, stride=STRIDE):
    """Evaluate one model in an isolated subprocess for clean GPU state."""
    label = LABEL_MAP[key]
    log.info("=" * 60)
    log.info("Evaluating: %s  [dataset=%s, tokens=%d, max_len=%d, stride=%d]  (subprocess-isolated)",
             label, dataset, eval_tokens, max_len, stride)
    log.info("=" * 60)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_subprocess_worker, args=(key, dataset, eval_tokens, max_len, stride, q))
    p.start()
    p.join()

    if p.exitcode != 0:
        return {"status": "error", "error": f"subprocess exited with code {p.exitcode}",
                "disk_size": DISK_SIZE_MAP[key]}
    return q.get()


def print_report(results, dataset="wikitext2", key_suffix="", eval_tokens=EVAL_TOKENS,
                  max_len=MAX_LEN, stride=STRIDE):
    ds_label = "wikitext-2 test" if dataset == "wikitext2" else "Korean Wikipedia"
    print("\n" + "=" * 76)
    print(f"PERPLEXITY BENCHMARK  —  {ds_label} (lower PPL = better)")
    print(f"Eval config: {eval_tokens} tokens, window={max_len}, stride={stride}")
    print("=" * 76)
    print(f"{'Model':<18} {'Disk':>9} {'PPL':>9} {'ΔPPL':>9} {'VRAM Δ':>8} {'Eval s':>8}")
    print("-" * 76)

    base_ppl = None
    for key, label, disk_size, _ in MODELS:
        rkey = key + key_suffix
        r = results.get(rkey, {})
        if r.get("status") == "ok":
            ppl_val = r["perplexity"]
            ppl_str = f"{ppl_val:.2f}"
            if base_ppl is None:
                base_ppl = ppl_val
                delta_str = "(baseline)"
            else:
                delta = ppl_val - base_ppl
                delta_str = f"+{delta:.2f}" if delta >= 0 else f"{delta:.2f}"
            vram = f"{r.get('vram_delta_gb', '?'):.2f} GB"
            eval_s = f"{r.get('eval_time_s', '?')}"
        else:
            ppl_str = delta_str = "ERROR"
            vram = eval_s = "-"

        print(f"{label:<18} {disk_size:>9} {ppl_str:>9} {delta_str:>9} {vram:>8} {eval_s:>8}")

    print("=" * 76)
    print("* BnB NF4: in-memory estimate, loaded on-the-fly from HF cache")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(LOAD_FN_MAP.keys()),
                        default=list(LOAD_FN_MAP.keys()),
                        help="Which models to evaluate (default: all)")
    parser.add_argument("--dataset", choices=["wikitext2", "korean_wiki"],
                        default="wikitext2",
                        help="Evaluation dataset (default: wikitext2)")
    parser.add_argument("--eval-tokens", type=int, default=EVAL_TOKENS,
                        help=f"Total tokens to evaluate (default: {EVAL_TOKENS})")
    parser.add_argument("--max-len", type=int, default=MAX_LEN,
                        help=f"Sliding-window context length (default: {MAX_LEN}). "
                             "Increase to test whether short-context PPL is overestimated.")
    parser.add_argument("--stride", type=int, default=STRIDE,
                        help=f"Sliding-window stride (default: {STRIDE})")
    parser.add_argument("--merge", action="store_true",
                        help="Load existing results JSON and update with new results")
    parser.add_argument("--tag", default="",
                        help="Extra suffix appended to result keys, e.g. '_ctx1024' "
                             "to keep multiple max-len runs side by side in one JSON")
    args = parser.parse_args()

    # Korean 결과는 _ko suffix로 별도 키에 저장해 두 언어 결과를 한 JSON에 공존
    key_suffix = ("_ko" if args.dataset == "korean_wiki" else "") + args.tag

    results = {}
    if args.merge and RESULT_PATH.exists():
        results = json.loads(RESULT_PATH.read_text())
        log.info("Loaded %d existing results from %s", len(results), RESULT_PATH)

    for key in args.models:
        results[key + key_suffix] = run_eval(key, dataset=args.dataset,
                                             eval_tokens=args.eval_tokens,
                                             max_len=args.max_len, stride=args.stride)

    print_report(results, dataset=args.dataset, key_suffix=key_suffix,
                 eval_tokens=args.eval_tokens, max_len=args.max_len, stride=args.stride)

    RESULT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("Results saved → %s", RESULT_PATH)


if __name__ == "__main__":
    main()
