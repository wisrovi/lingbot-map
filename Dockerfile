# ==============================================================================
# Dockerfile Oficial de Producción - LingBot-Map
# wisrovi/lingbot:v1.0
# Optimizado para inferencia multi-GPU NVIDIA (L4, A100, H100, RTX)
# ==============================================================================

FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

LABEL maintainer="wisrovi.rodriguez@gmail.com"
LABEL description="LingBot-Map 3D Visual Odometry & Dense Reconstruction Production Image"
LABEL version="1.1"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Dependencias de sistema para OpenCV y visualización 3D
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalar dependencias Python
RUN pip install --no-cache-dir \
    opencv-python-headless \
    pillow \
    tqdm \
    trimesh \
    plyfile \
    scipy \
    einops \
    viser \
    matplotlib \
    onnxruntime-gpu \
    requests

# Copiar el código fuente del proyecto y modelos
COPY lingbot_map/ /app/lingbot_map/
COPY demo.py /app/demo.py
COPY scripts/docker_pipeline.py /app/docker_pipeline.py
COPY skyseg.onnx /app/skyseg.onnx
COPY lingbot-map.pt /app/lingbot-map.pt

# Directorios de montaje estándar
RUN mkdir -p /input /output

ENTRYPOINT ["python", "/app/docker_pipeline.py"]
CMD ["--input", "/input", "--output", "/output", "--fps", "6.0"]
