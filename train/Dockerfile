FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip git wget build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip

# Install PyTorch with CUDA 11.8
RUN python3 -m pip install --no-cache-dir "torch==2.4.1+cu118" --extra-index-url https://download.pytorch.org/whl/cu118

# Install training libraries
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt
# Copy training script and UI
COPY train.py .
COPY ui.py .
COPY static ./static

# Expose UI port
EXPOSE 9000

# Default command: run the trainer UI (uvicorn). Training jobs are started from the UI.
CMD ["uvicorn", "ui:APP", "--host", "0.0.0.0", "--port", "9000"]
