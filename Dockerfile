# CancerSubtypeXplore - CPU Dockerfile (reproducible & portable)
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps for common scientific Python stacks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency list first for better layer caching
COPY requirements.txt /app/requirements.txt

# Install dependencies
RUN pip install --no-cache-dir -r /app/requirements.txt

# Install CPU-only PyTorch (recommended for reproducibility in Docker)
# If your requirements.txt already pins torch, remove this line to avoid conflicts.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio

# Copy the rest of the source code
COPY . /app

# Optional: reproducibility env (harmless on CPU; useful if user switches to CUDA)
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

EXPOSE 8000

# IMPORTANT: Adjust module path if your entry is different.
# Based on your double-folder structure:
#   CancerSubtypeXplore_backup/CancerSubtypeXplore_backup/main.py  (FastAPI app named: app)
# CMD ["uvicorn", "CancerSubtypeXplore.CancerSubtypeXplore.main:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
