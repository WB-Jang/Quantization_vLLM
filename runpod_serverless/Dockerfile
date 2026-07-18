# RunPod Serverless 워커 이미지 — 양자화된 vLLM 모델 서빙
#
# 모델 가중치는 이미지에 굽지 않고 RunPod Network Volume(/runpod-volume)에서 읽는다.
# 이유: AWQ/GPTQ(~5GB)는 구워도 되지만 13B~34B급은 이미지가 수십 GB로 커져
# 양자화 방식(6종)마다 이미지를 새로 빌드/푸시하는 것이 비효율적이다.
# → 볼륨에 모델을 두고 MODEL_PATH 환경변수만 바꿔 같은 이미지를 재사용한다.
#
# 빌드:
#   docker build -t <user>/quant-vllm-serverless:latest -f runpod_serverless/Dockerfile .
#   docker push <user>/quant-vllm-serverless:latest
#
# RunPod 콘솔에서 엔드포인트 생성 시:
#   - Container Image: 위에서 push한 이미지
#   - Network Volume: 양자화된 모델을 올려둔 볼륨을 /runpod-volume에 연결
#   - Env: MODEL_PATH, QUANTIZATION (아래 handler.py 주석 참고)

FROM vllm/vllm-openai:latest

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY runpod_serverless/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY runpod_serverless/handler.py /app/handler.py

# vllm/vllm-openai 이미지의 기본 ENTRYPOINT(api_server)를 오버라이드
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
