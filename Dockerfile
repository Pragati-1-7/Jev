# syntax=docker/dockerfile:1.7
# JEV Lab: API + dashboard in one small image.
#   docker build -t jev-lab .
#   docker run -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 jev-lab

# ── 1. Build the React dashboard ────────────────────────────────────────────
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ── 2. Python runtime ───────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JEV_LAB_HOST=0.0.0.0 \
    JEV_LAB_PORT=8000 \
    JEV_LOG_FORMAT=json \
    JEV_LAB_ROOT=/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 jev
WORKDIR /app
COPY deploy/requirements-lab.txt ./
RUN pip install -r requirements-lab.txt
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-deps .
COPY artifacts/lab/ artifacts/lab/
COPY --from=web /web/dist web/dist
RUN chown -R jev:jev /app
USER jev
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health/live || exit 1
CMD ["jev-lab", "--no-browser"]
