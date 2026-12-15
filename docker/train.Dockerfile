# GPU training/eval image: PyTorch (CUDA 12.8, Blackwell-ready) + Anomalib + Keras 3 on the torch backend.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
ENV PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1 KERAS_BACKEND=torch PYTHONPATH=/work/src
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --break-system-packages "anomalib[core]==2.9.1" "keras==3.16.0" "scikit-learn>=1.7" "opencv-python-headless>=4.11" "onnx>=1.19" "onnxruntime>=1.23" "onnxscript>=0.5" pytest
WORKDIR /work
