FROM rust:1-slim-trixie AS tinyasr
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git /src \
    && cd /src && git sparse-checkout set src include \
    && git checkout 8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0 \
    && cargo rustc --release --features c-api --crate-type cdylib
ADD --checksum=sha256:5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53 \
    https://huggingface.co/TelegramMessenger/TinyASR/resolve/fd84d0d9d53869464859e521b7e783ddae89f056/models/en-ru-uk.tzf.gz /out/
ADD --checksum=sha256:4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13 \
    https://huggingface.co/TelegramMessenger/TinyASR/resolve/fd84d0d9d53869464859e521b7e783ddae89f056/models/silero_vad.onnx.gz /out/
RUN gunzip /out/*.gz && cp /src/target/release/libtinyasr.so /src/LICENSE /out/

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir faster-whisper==1.2.1 av==18.1.0 numpy==2.5.4 onnx==1.23.2 \
    sherpa-onnx==2.0.1+cuda12.cudnn9.onnxruntime1.28.2 \
    -f https://k2-fsa.github.io/sherpa/onnx/cuda.html

RUN pip install --no-cache-dir nvidia-cublas-cu12==12.8.4.1 nvidia-cudnn-cu12==9.10.2.21 \
    nvidia-cuda-runtime-cu12==12.8.90 nvidia-cufft-cu12==11.3.3.83 nvidia-curand-cu12==10.3.9.90 \
    nvidia-nvjitlink-cu12==12.8.93

ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.12/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.12/site-packages/nvidia/curand/lib:/usr/local/lib/python3.12/site-packages/nvidia/nvjitlink/lib

RUN pip install --no-cache-dir pip==26.3

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 --retries 10 --resume-retries 50 torch==2.8.0 torchaudio==2.8.0

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 --retries 10 --resume-retries 50 pyannote.audio==4.0.4

# Новые зависимости добавлять отдельным RUN здесь, ниже существующих:
# правка слоёв выше заставляет заново скачивать библиотеки CUDA и PyTorch.

COPY --from=tinyasr /out /opt/tinyasr

WORKDIR /app
COPY recognize.py tinyasr.py worker.py refine.py segmodel.py ./

ENV MODELS_DIR=/models \
    INCOMING_DIR=/data/incoming \
    TRANSCRIPTS_DIR=/data/transcripts \
    HF_HOME=/cache/huggingface

CMD ["python", "-u", "worker.py"]
