# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fastapi>=0.110",
#     "uvicorn[standard]",
#     "httpx",
#     "numpy",
#     "python-dateutil",
#     "python-dotenv",
#     "markdown",
#     "pillow",
#     "duckdb",
#     "beautifulsoup4",
# ]
# ///
"""Task Agent API: FastAPI service that runs plain-English tasks through an LLM agent.

Endpoints
    POST /run?task=...   run a task (task may also be sent as JSON: {"task": "..."})
    GET  /read?path=...  return a file's contents as plain text (only inside DATA_DIR)
    GET  /health         service and LLM configuration status
    GET  /tools          the tools the agent can use
    GET  /               demo web page
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from task_agent import __version__
from task_agent.agent import Agent, TaskRejected
from task_agent.config import get_settings
from task_agent.llm import LLMError
from task_agent.sandbox import SandboxError, safe_path
from task_agent.tools import REGISTRY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("task_agent")

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Task Agent API",
    version=__version__,
    description="An LLM-based automation agent that turns plain-English tasks into secure file and data workflows.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


async def _task_from_request(request: Request, task: str | None) -> str:
    """Accept the task as ?task=..., a JSON body {"task": ...}, or a raw text body."""
    if task:
        return task
    body = await request.body()
    if body:
        try:
            data = await request.json()
            if isinstance(data, dict) and data.get("task"):
                return str(data["task"])
        except ValueError:
            return body.decode("utf-8", errors="replace")
    raise HTTPException(status_code=400, detail="Provide a task as ?task=... or JSON {\"task\": \"...\"}")


@app.post("/run")
async def run_task(request: Request, task: str | None = Query(None, description="Plain-English task description")):
    task_text = (await _task_from_request(request, task)).strip()
    if not task_text:
        raise HTTPException(status_code=400, detail="Task is empty")
    log.info("task received: %s", task_text[:200])
    try:
        result = await run_in_threadpool(Agent().run, task_text)
    except TaskRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - unexpected failure
        log.exception("agent crashed")
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc
    return {"status": "success", **result.to_dict()}


@app.get("/read", response_class=PlainTextResponse)
async def read_file(path: str = Query(..., description="File path inside the data directory")):
    try:
        target = safe_path(path)
    except SandboxError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    data = target.read_bytes()
    try:
        return PlainTextResponse(data.decode("utf-8"))
    except UnicodeDecodeError:  # binary file such as an image
        return FileResponse(target)


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "llm_configured": settings.llm_configured,
        "model": settings.llm_model,
        "data_dir": str(settings.data_dir),
    }


@app.get("/tools")
async def list_tools():
    return [{"name": t.name, "description": t.description} for t in REGISTRY.values()]


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
