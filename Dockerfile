FROM python:3.12-slim

ENV MUJOCO_GL=osmesa \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libosmesa6 \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy repository including pre-built web/ frontend and models/builtin/ assets
COPY . .

# Install lightweight cross-platform core + `mujolab` CLI entrypoint
RUN pip install --no-cache-dir -e .

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8765/api/health || exit 1

CMD ["mujolab", "serve", "--host", "0.0.0.0", "--port", "8765"]
