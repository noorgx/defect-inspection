# CPU serving image: ONNX Runtime + Gradio + Label Studio SDK. No PyTorch.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONPATH=/srv/src
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install "onnxruntime==1.23.2" "gradio>=6.0,<7" "opencv-python-headless>=4.11" "numpy<3" "httpx>=0.28" "label-studio-sdk>=2.0" pytest
WORKDIR /srv
COPY src ./src
COPY app ./app
EXPOSE 7860
CMD ["python", "app/app.py"]
