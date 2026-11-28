FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir faster-whisper==1.2.1 av==18.1.0 numpy==2.5.4 \
    sherpa-onnx==2.0.1+cuda12.cudnn9.onnxruntime1.28.2 \
    -f https://k2-fsa.github.io/sherpa/onnx/cuda.html

RUN pip install --no-cache-dir nvidia-cublas-cu12==12.4.5.8 nvidia-cudnn-cu12==9.1.0.70 \
    nvidia-cuda-runtime-cu12==12.4.127 nvidia-cufft-cu12==11.2.1.3 nvidia-curand-cu12==10.3.5.147

ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.12/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.12/site-packages/nvidia/curand/lib

WORKDIR /app
COPY recognize.py worker.py refine.py ./

ENV MODELS_DIR=/models \
    INCOMING_DIR=/data/incoming \
    TRANSCRIPTS_DIR=/data/transcripts \
    HF_HOME=/cache/huggingface

CMD ["python", "-u", "worker.py"]
