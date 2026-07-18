"""
Orchestrator: connects to RunPod, runs all quantization methods,
benchmarks each with vLLM, and prints a comparison report.

Usage:
    python main.py                          # run all methods
    python main.py --methods awq gptq fp8   # run specific methods
    python main.py --skip-runpod            # run locally (no pod creation)
    python main.py --serve awq              # serve one method via API (blocking, local process)
    python main.py --serve-remote gpt_oss   # serve on a fresh RunPod pod (Poetry, no Docker)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ALL_METHODS = ["awq", "gptq", "bnb", "fp8", "int8_w8a8", "aqlm", "squeezellm"]
# MoE 계열은 로컬 8GB 불가(RunPod A100/H100 전용) — 기본 실행 대상(ALL_METHODS)에서는 제외하고
# `--methods moe_fp8`로 명시했을 때만 실행되게 한다.
MOE_METHODS = ["moe_fp8"]
# 이미 사전 양자화되어 배포된 "더 큰 모델" 후보 (재양자화 없이 서빙만) — 역시 로컬 8GB 불가.
BIG_METHODS = ["gpt_oss"]

QUANTIZER_MAP = {
    "awq":       ("quantize.awq",        "AWQQuantizer"),
    "gptq":      ("quantize.gptq",       "GPTQQuantizer"),
    "bnb":       ("quantize.bnb",        "BitsAndBytesQuantizer"),
    "fp8":       ("quantize.fp8",        "FP8Quantizer"),
    "int8_w8a8": ("quantize.int8_w8a8",  "INT8W8A8Quantizer"),
    "aqlm":      ("quantize.aqlm",       "AQLMQuantizer"),
    "squeezellm":("quantize.squeezellm", "SqueezeLLMQuantizer"),
    "moe_fp8":   ("quantize.moe_fp8",    "MoEFP8Quantizer"),
    "gpt_oss":   ("quantize.gpt_oss",    "GptOssQuantizer"),
}
SERVABLE_METHODS = ALL_METHODS + MOE_METHODS + BIG_METHODS


def get_quantizer(method: str):
    module_path, class_name = QUANTIZER_MAP[method]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)()


def run_quantization(methods: list[str]) -> dict[str, dict]:
    results = {}
    for method in methods:
        log.info("=" * 60)
        log.info("Quantizing with method: %s", method.upper())
        log.info("=" * 60)
        try:
            quantizer = get_quantizer(method)
            quantizer.quantize()
            results[method] = {"status": "success", "vllm_kwargs": quantizer.get_vllm_kwargs()}
        except Exception as exc:
            log.error("[%s] Quantization failed: %s", method, exc, exc_info=True)
            results[method] = {"status": "failed", "error": str(exc)}
    return results


def run_benchmarks(results: dict[str, dict]) -> dict[str, dict]:
    from serve.vllm_server import VLLMInferenceServer

    bench_results = {}
    for method, info in results.items():
        if info["status"] != "success":
            bench_results[method] = {"status": "skipped"}
            continue

        log.info("Benchmarking: %s", method.upper())
        try:
            server = VLLMInferenceServer(info["vllm_kwargs"])
            server.load()
            bench = server.benchmark()
            bench_results[method] = {"status": "success", **bench}
            log.info("  [%s] %s", method, bench)
        except Exception as exc:
            log.error("[%s] Benchmark failed: %s", method, exc)
            bench_results[method] = {"status": "failed", "error": str(exc)}

    return bench_results


def print_report(quant_results: dict, bench_results: dict):
    print("\n" + "=" * 70)
    print("QUANTIZATION + BENCHMARK REPORT")
    print("=" * 70)
    header = f"{'Method':<14} {'Quant':<10} {'Bench':<10} {'Avg Lat (s)':<14} {'Throughput':<12}"
    print(header)
    print("-" * 70)
    for method in ALL_METHODS:
        q = quant_results.get(method, {})
        b = bench_results.get(method, {})
        q_status = q.get("status", "not run")
        b_status = b.get("status", "not run")
        lat = f"{b.get('avg_latency_s', '-')}"
        tput = f"{b.get('throughput_req_per_s', '-')} req/s"
        print(f"{method:<14} {q_status:<10} {b_status:<10} {lat:<14} {tput:<12}")
    print("=" * 70)


def remote_run(methods: list[str], run_benchmarks_flag: bool):
    """
    RunPod Pod을 띄우고 Poetry로 이 프로젝트를 그대로 설치해 실행한다.

    예전에는 Pod에서 vllm/autoawq/gptqmodel 등을 낱개로 pip install하는 인라인 스크립트를
    올려 돌렸다. 이제는 pyproject.toml/poetry.lock을 업로드해 `poetry install`로 로컬/Docker와
    동일한 의존성 조합을 그대로 재현한다 — 별도 이미지를 빌드/푸시할 필요가 없다.
    """
    from runpod_connect import RunPodSession

    with RunPodSession() as session:
        log.info("Uploading project files to pod...")
        _upload_project(session)
        session.install_poetry()
        session.poetry_install()

        cmd = "cd /root/quantization_project && poetry run python main.py --skip-runpod"
        if methods != ALL_METHODS:
            cmd += " --methods " + " ".join(methods)
        if run_benchmarks_flag:
            cmd += " --benchmark"

        log.info("Running quantization on pod (poetry run)...")
        _, _, exit_code = session.exec(cmd)
        if exit_code != 0:
            log.error("Remote execution failed with exit code %d", exit_code)
            sys.exit(1)
        log.info("Downloading results from pod...")
        _download_results(session)


def remote_serve(method: str, extra_pip: str = ""):
    """
    RunPod Pod에서 vLLM OpenAI 호환 서버를 띄운다 (Poetry 기반, Docker 이미지 빌드/푸시 없음).

    gpt-oss처럼 이 프로젝트가 고정한 vllm/transformers 버전보다 최신이 필요한 모델은
    --remote-extra-pip으로 poetry.lock을 건드리지 않고 이번 세션에서만 상향 설치한다.
    Pod은 포그라운드로 서버를 실행하며 블로킹된다 — 다 쓰면 로컬에서 Ctrl+C로 종료해야
    Pod도 함께 정리된다(안 그러면 계속 과금됨).
    """
    from runpod_connect import RunPodSession

    with RunPodSession() as session:
        log.info("Uploading project files to pod...")
        _upload_project(session)
        session.install_poetry()
        session.poetry_install()
        if extra_pip:
            session.poetry_pip_install(extra_pip)

        host, port = session.get_service_url(8000)
        log.info("=" * 60)
        log.info("vLLM OpenAI 호환 API가 곧 http://%s:%s 에서 서빙됩니다.", host, port)
        log.info("serve/runpod_client.py 사용 시: RUNPOD_POD_HOST=%s RUNPOD_POD_PORT=%s", host, port)
        log.info("=" * 60)

        cmd = f"cd /root/quantization_project && poetry run python main.py --skip-runpod --serve {method}"
        session.exec(cmd)


def _upload_project(session):
    sftp = session.ssh.open_sftp()
    root = Path(__file__).parent

    sftp.mkdir("/root/quantization_project")
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        remote = f"/root/quantization_project/{rel}"
        remote_dir = str(Path(remote).parent)
        try:
            sftp.mkdir(remote_dir)
        except OSError:
            pass
        sftp.put(str(path), remote)

    for fname in [".env", "pyproject.toml", "poetry.lock"]:
        local = root / fname
        if local.exists():
            sftp.put(str(local), f"/root/quantization_project/{fname}")

    sftp.close()


def _download_results(session):
    import tarfile
    _, _, _ = session.exec("tar -czf /tmp/quantized_models.tar.gz -C /root/quantization_project quantized_models")
    sftp = session.ssh.open_sftp()
    local_tar = "/tmp/quantized_models.tar.gz"
    sftp.get("/tmp/quantized_models.tar.gz", local_tar)
    sftp.close()
    with tarfile.open(local_tar) as tar:
        tar.extractall(Path(__file__).parent)
    log.info("Results downloaded to ./quantized_models/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS + MOE_METHODS, default=ALL_METHODS)
    parser.add_argument("--skip-runpod", action="store_true", help="Run locally without creating a pod")
    parser.add_argument("--benchmark", action="store_true", help="Run vLLM inference benchmark after quantization")
    parser.add_argument("--serve", choices=SERVABLE_METHODS, help="Serve a single method via OpenAI-compatible API (local process)")
    parser.add_argument("--serve-remote", choices=SERVABLE_METHODS,
                        help="Serve a method on a fresh RunPod pod (Poetry-based, no Docker)")
    parser.add_argument("--remote-extra-pip", default="",
                        help="With --serve-remote: extra `pip install -U ...` args for that pod session only "
                             "(e.g. a newer vllm/transformers for gpt-oss), without touching poetry.lock")
    args = parser.parse_args()

    if args.serve_remote:
        remote_serve(args.serve_remote, extra_pip=args.remote_extra_pip)
        return

    if args.serve:
        quantizer = get_quantizer(args.serve)
        from serve.vllm_server import serve_api
        serve_api(quantizer.get_vllm_kwargs())
        return

    if args.skip_runpod:
        quant_results = run_quantization(args.methods)
        bench_results = run_benchmarks(quant_results) if args.benchmark else {}
        print_report(quant_results, bench_results)

        report_path = Path("quantization_report.json")
        with open(report_path, "w") as f:
            json.dump({"quantization": quant_results, "benchmarks": bench_results}, f, indent=2)
        log.info("Report saved to %s", report_path)
    else:
        remote_run(args.methods, args.benchmark)


if __name__ == "__main__":
    main()
