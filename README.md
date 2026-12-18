# Task Agent API

[![CI](https://github.com/Sandhya152004/task-agent-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Sandhya152004/task-agent-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

An **LLM-based automation agent** exposed as a REST API. You send a task in plain English (or any
language). The agent uses **OpenAI function calling** to choose from 21 tools, runs them inside a
sandboxed data folder, and returns a step-by-step trace of what it did.

```bash
curl -X POST "http://localhost:8000/run" \
  -H "Content-Type: application/json" \
  -d '{"task": "Using embeddings, find the two most similar comments in /data/comments.txt and write them to /data/similar.txt"}'
```

```jsonc
// example response (abbreviated)
{
  "status": "success",
  "answer": "Found the most similar pair of comments and saved them to /data/similar.txt.",
  "steps": [
    {
      "tool": "find_most_similar_pair",
      "arguments": {"input_path": "/data/comments.txt", "output_path": "/data/similar.txt"},
      "ok": true,
      "result": "Most similar (cosine 0.912): ...",
      "duration_ms": 1840
    }
  ],
  "duration_ms": 3120
}
```

## Features

- **LLM agent with function calling.** The model reads the task, picks tools, sees their results
  and can retry after errors (up to `MAX_AGENT_STEPS`). Nothing depends on fixed keywords, so tasks
  can be worded freely or written in another language.
- **LLM pipelines**
  - *OCR-style document extraction* from images with a vision model (`gpt-4o-mini`)
  - *Semantic similarity search* with embeddings (`text-embedding-3-small`) and cosine similarity
  - *Information extraction* from unstructured text such as emails
  - *Speech-to-text* (Whisper, or Gemini when a key is given)
- **Automated data workflows:** SQL on SQLite or DuckDB (CSV/Parquet too), JSON sorting, date
  parsing, log processing, Markdown indexing and conversion, web scraping, API calls, image
  resizing, Git commits, Prettier formatting.
- **Secure file processing**
  - Every path goes through a sandbox that keeps all reads and writes inside `DATA_DIR`. Path
    traversal (`../`) and symlink escapes are blocked.
  - There is no delete tool, and databases are opened **read-only**.
  - SQL cannot reach the file system either: DuckDB runs with external access disabled and its
    configuration locked, and SQLite `ATTACH` is denied, so a query cannot read or write files
    outside the data folder.
  - `/read` refuses files outside the data folder (`403`).
  - Remote scripts can only run from an allow-list of hosts.
  - The Docker container runs as a non-root user.
- **Works with any OpenAI-compatible provider:** OpenAI, the IIT Madras AI Proxy, Gemini's OpenAI
  endpoint, Groq, or a local server. Only environment variables need to change.
- **Demo web UI** at `/`, interactive API docs at `/docs`, 41 automated tests, GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    C[Client / Web UI] -->|POST /run| API[FastAPI app.py]
    API --> A[Agent loop<br/>task_agent/agent.py]
    A <-->|chat + tool schemas| L[(LLM provider<br/>OpenAI-compatible)]
    A -->|tool calls| T[Tool registry<br/>task_agent/tools.py]
    T --> S{Sandbox<br/>safe_path}
    S -->|allowed| D[(DATA_DIR /data)]
    S -.->|blocked| X[Outside paths]
    T -->|embeddings / vision| L
    C -->|GET /read| API
```

| Module | Responsibility |
| --- | --- |
| `app.py` | FastAPI endpoints, input handling, HTTP error mapping |
| `task_agent/agent.py` | Function-calling loop, step tracing, error recovery |
| `task_agent/tools.py` | The 21 tools plus their JSON schemas |
| `task_agent/llm.py` | Small client for chat, vision, embeddings and transcription |
| `task_agent/sandbox.py` | Path validation that keeps the agent inside `DATA_DIR` |
| `task_agent/config.py` | Settings from environment variables / `.env` |

## Quick start

### With Docker (recommended)

```bash
cp .env.example .env          # then put your API key in .env
docker compose up --build
```

Open http://localhost:8000 for the demo UI. Files are stored in `./data` on your machine.

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # add your API key, set DATA_DIR=./data
uvicorn app:app --reload
```

Or simply `uv run app.py`, which reads the dependencies from the script header.

Generate sample data to play with:

```bash
pip install faker
python scripts/datagen.py you@example.com --root ./data
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/run?task=...` | Run a task. The task can also be sent as a JSON body `{"task": "..."}`. Returns `200` with a step trace, `400` if the task is unclear or blocked by the sandbox, `502` if the LLM provider fails. |
| `GET` | `/read?path=...` | Return a file from the data folder (text as plain text, images as images). `403` outside the folder, `404` if missing. |
| `GET` | `/health` | Status, model name and whether an API key is configured |
| `GET` | `/tools` | List of available tools |
| `GET` | `/docs` | Interactive OpenAPI documentation |

## Tools

| Tool | What it does |
| --- | --- |
| `list_directory`, `read_file`, `write_file` | Basic file access inside the data folder |
| `run_script_from_url` | Run a Python script from an allow-listed URL with `uv run` |
| `format_with_prettier` | Format a file in place with Prettier |
| `count_weekday` | Count dates (in any format) that fall on a given weekday |
| `sort_json_array` | Sort a JSON array of objects by several keys |
| `first_lines_of_recent_files` | First line of the N most recent files (e.g. logs) |
| `index_markdown_titles` | JSON index of the first H1 of every Markdown file |
| `query_database` | Read-only SQL on SQLite / DuckDB |
| `query_file_with_duckdb` | SQL over a CSV/Parquet file or URL with DuckDB |
| `filter_csv` | Filter CSV rows to JSON |
| `llm_extract_from_text` | LLM-based extraction from text (e.g. an email's sender) |
| `ocr_extract_from_image` | Vision-LLM OCR of document images |
| `find_most_similar_pair` | Embedding-based semantic similarity search |
| `transcribe_audio` | Speech-to-text (Whisper or Gemini) |
| `http_request` | Call an API with custom method, headers and body |
| `scrape_web_page` | Extract text from a web page with a CSS selector |
| `markdown_to_html` | Convert Markdown (file or URL) to HTML |
| `resize_image` | Resize or compress images (file or URL) |
| `git_clone_and_commit` | Clone a repo into the data folder and commit a file |

Adding a tool means writing one Python function with the `@tool(...)` decorator. Its JSON schema
is sent to the LLM automatically.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | (none) | API key (`OPENAI_API_KEY` and `AIPROXY_TOKEN` also work) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Chat and vision model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `TRANSCRIPTION_MODEL` | `whisper-1` | Speech-to-text model |
| `DATA_DIR` | `/data` | The only folder the agent may access |
| `MAX_AGENT_STEPS` | `8` | Maximum tool-calling rounds per task |
| `ALLOWED_SCRIPT_HOSTS` | `raw.githubusercontent.com` | Hosts `run_script_from_url` may download from |

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake LLM, so they run offline without an API key. They check every deterministic
tool against the expected answers of the course evaluator, the sandbox (traversal, symlinks,
read-only databases), and the API's input formats and error codes.

### Benchmark

`scripts/evaluate.py` is the official evaluator for the IIT Madras *Tools in Data Science*
Project 1: 20 tasks, with varied wording and one task in Spanish. Start the server with
`DATA_DIR=/data`, then run:

```bash
cd scripts
OPENAI_API_KEY=... python evaluate.py --email you@example.com
```

## Background

This started as Project 1 of the *Tools in Data Science* course in the IIT Madras BS in Data
Science. It was later rebuilt into a general-purpose agent: function calling instead of keyword
matching, a security sandbox, more tools, tests, CI and a demo UI. `scripts/datagen.py` and
`scripts/evaluate.py` are the course's official data generator and evaluator, kept for
benchmarking.

## License

MIT, see [LICENSE](LICENSE).
