FROM python:3.12-slim-bookworm

# Node.js is needed for the Prettier formatting tool; uv runs remote data-generation scripts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY task_agent/ task_agent/
COPY static/ static/

# Run as a non-root user; the agent may only touch /data.
RUN useradd --create-home agent && mkdir -p /data && chown agent:agent /data
USER agent
ENV DATA_DIR=/data PYTHONUNBUFFERED=1 PATH="/home/agent/.local/bin:${PATH}"
VOLUME ["/data"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
