"""The agent's toolbox.

Each tool is a plain Python function plus a JSON schema, so the LLM can pick it via
OpenAI function calling. Every file path goes through :func:`safe_path`, which keeps
all reads and writes inside DATA_DIR. No tool can delete data.
"""

from __future__ import annotations

import base64
import csv
import json
import mimetypes
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
import numpy as np
from dateutil.parser import parse as parse_date

from .config import get_settings
from .llm import LLMClient
from .sandbox import safe_path

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_FETCH_BYTES = 5 * 1024 * 1024


class ToolError(RuntimeError):
    """A tool could not complete; the message is shown to the LLM so it can recover."""


@dataclass
class ToolContext:
    llm: LLMClient


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]
    required: list[str] = field(default_factory=list)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.parameters, "required": self.required},
            },
        }


REGISTRY: dict[str, Tool] = {}


def tool(description: str, parameters: dict[str, Any], required: list[str] | None = None):
    """Register a function as an agent tool."""

    def decorator(func: Callable[..., str]) -> Callable[..., str]:
        REGISTRY[func.__name__] = Tool(func.__name__, description, parameters, func, required or list(parameters))
        return func

    return decorator


def tool_schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in REGISTRY.values()]


def call_tool(name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
    if name not in REGISTRY:
        raise ToolError(f"Unknown tool: {name}")
    return REGISTRY[name].func(ctx=ctx, **arguments)


def _str(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _lock_down_duckdb(con) -> None:
    """Stop SQL from reaching the file system: no read_csv('/elsewhere'), no COPY ... TO, no extensions."""
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def _sqlite_authorizer(action, *_):
    """Deny ATTACH/DETACH so a query cannot open or create database files outside the sandbox."""
    return sqlite3.SQLITE_DENY if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


# --------------------------------------------------------------------------- files


@tool("List files and folders in a directory inside the data directory.", {"path": _str("Directory path, e.g. /data")})
def list_directory(path: str, ctx: ToolContext) -> str:
    folder = safe_path(path, must_exist=True)
    entries = sorted(p.relative_to(folder).as_posix() + ("/" if p.is_dir() else "") for p in folder.iterdir())
    return "\n".join(entries[:200]) or "(empty)"


@tool(
    "Read a text file (first 4000 characters) so you can inspect its contents before acting.",
    {"path": _str("File path, e.g. /data/email.txt")},
)
def read_file(path: str, ctx: ToolContext) -> str:
    return safe_path(path, must_exist=True).read_text(encoding="utf-8", errors="replace")[:4000]


@tool(
    "Write text to a file (creates or overwrites it). Use for simple answers the task asks you to save.",
    {"path": _str("Output file path"), "content": _str("Exact text to write")},
)
def write_file(path: str, content: str, ctx: ToolContext) -> str:
    target = safe_path(path)
    _write_text(target, content)
    return f"Wrote {len(content)} characters to {target}"


# --------------------------------------------------------------------- data tasks


@tool(
    "Download a Python script from a URL and run it with `uv run`, passing the given arguments. "
    "Installs uv first if it is missing. Only trusted hosts are allowed.",
    {
        "url": _str("https:// URL of the .py script"),
        "args": {"type": "array", "items": {"type": "string"}, "description": "Command-line arguments"},
    },
)
def run_script_from_url(url: str, args: list[str], ctx: ToolContext) -> str:
    settings = get_settings()
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in settings.allowed_script_hosts:
        raise ToolError(f"Refusing to run scripts from {parsed.hostname}; allowed hosts: {settings.allowed_script_hosts}")
    if not shutil.which("uv"):
        subprocess.run(["pip", "install", "--quiet", "uv"], check=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["uv", "run", url, *args], cwd=settings.data_dir, capture_output=True, text=True, timeout=300
    )
    if proc.returncode != 0:
        raise ToolError(f"Script failed (exit {proc.returncode}): {proc.stderr[-800:]}")
    return (proc.stdout[-800:] or "Script finished successfully.").strip()


@tool(
    "Format a file in place with Prettier (via npx).",
    {"path": _str("File to format"), "prettier_version": _str("npm package spec, e.g. prettier@3.4.2")},
    required=["path"],
)
def format_with_prettier(path: str, ctx: ToolContext, prettier_version: str = "prettier@3.4.2") -> str:
    target = safe_path(path, must_exist=True)
    if not prettier_version.startswith("prettier"):
        raise ToolError("prettier_version must look like prettier@x.y.z")
    npx = shutil.which("npx")
    if not npx:
        raise ToolError("Node.js/npx is not installed on the server")
    # Run from the file's folder and ignore .gitignore/.prettierignore, which would otherwise make Prettier skip the file.
    proc = subprocess.run(
        [npx, "--yes", prettier_version, "--write", "--ignore-path", "", target.name],
        cwd=target.parent, capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise ToolError(f"Prettier failed: {proc.stderr[-500:]}")
    return f"Formatted {target} with {prettier_version}"


@tool(
    "Count how many dates in a file (one per line, any common date format) fall on a given weekday, "
    "and write just the number to the output file.",
    {
        "input_path": _str("File containing dates"),
        "weekday": {"type": "string", "enum": WEEKDAYS},
        "output_path": _str("Where to write the count"),
    },
)
def count_weekday(input_path: str, weekday: str, output_path: str, ctx: ToolContext) -> str:
    target_day = WEEKDAYS.index(weekday.capitalize())
    lines = safe_path(input_path, must_exist=True).read_text(encoding="utf-8").splitlines()
    count = sum(1 for line in lines if line.strip() and parse_date(line.strip()).weekday() == target_day)
    _write_text(safe_path(output_path), str(count))
    return f"{count} {weekday}s found"


@tool(
    "Sort a JSON array of objects by one or more keys (in priority order) and write the sorted JSON.",
    {
        "input_path": _str("JSON file containing an array"),
        "sort_keys": {"type": "array", "items": {"type": "string"}, "description": "Keys, e.g. ['last_name','first_name']"},
        "output_path": _str("Where to write the sorted JSON"),
    },
)
def sort_json_array(input_path: str, sort_keys: list[str], output_path: str, ctx: ToolContext) -> str:
    items = json.loads(safe_path(input_path, must_exist=True).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ToolError("The JSON file does not contain an array")
    items.sort(key=lambda item: tuple(str(item.get(k, "")) for k in sort_keys))
    _write_text(safe_path(output_path), json.dumps(items, indent=2))
    return f"Sorted {len(items)} items by {sort_keys}"


@tool(
    "Take the N most recently modified files with an extension in a folder and write the first line of each "
    "to the output file, most recent first.",
    {
        "directory": _str("Folder to scan, e.g. /data/logs"),
        "extension": _str("File extension, e.g. .log"),
        "count": {"type": "integer", "description": "How many files"},
        "output_path": _str("Where to write the lines"),
    },
)
def first_lines_of_recent_files(directory: str, extension: str, count: int, output_path: str, ctx: ToolContext) -> str:
    folder = safe_path(directory, must_exist=True)
    ext = extension if extension.startswith(".") else f".{extension}"
    files = sorted(folder.glob(f"*{ext}"), key=lambda p: p.stat().st_mtime, reverse=True)[:count]
    lines = []
    for f in files:
        with f.open(encoding="utf-8", errors="replace") as handle:
            lines.append(handle.readline().rstrip("\n"))
    _write_text(safe_path(output_path), "".join(line + "\n" for line in lines))
    return f"Wrote first lines of {len(files)} files"


@tool(
    "Find every Markdown file under a folder (recursively), take the first H1 heading ('# Title') of each, "
    "and write a JSON index mapping the file path relative to that folder to its title.",
    {"directory": _str("Folder, e.g. /data/docs"), "output_path": _str("Where to write the JSON index")},
)
def index_markdown_titles(directory: str, output_path: str, ctx: ToolContext) -> str:
    folder = safe_path(directory, must_exist=True)
    index: dict[str, str] = {}
    for md in sorted(folder.rglob("*.md")):
        with md.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("# "):
                    index[md.relative_to(folder).as_posix()] = line[2:].strip()
                    break
    _write_text(safe_path(output_path), json.dumps(index, indent=2))
    return f"Indexed {len(index)} Markdown files"


@tool(
    "Run a read-only SQL query on a SQLite (or DuckDB) database. If output_path is given, write the result: "
    "a single value is written as plain text, otherwise rows are written as JSON.",
    {
        "db_path": _str("Database file"),
        "query": _str("SQL SELECT query"),
        "output_path": _str("Optional file for the result"),
    },
    required=["db_path", "query"],
)
def query_database(db_path: str, query: str, ctx: ToolContext, output_path: str | None = None) -> str:
    db = safe_path(db_path, must_exist=True)
    if db.suffix == ".duckdb":
        import duckdb  # optional dependency

        conn = duckdb.connect(str(db), read_only=True)
        _lock_down_duckdb(conn)
    else:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # read-only: data can never be modified
        conn.set_authorizer(_sqlite_authorizer)
    try:
        rows = conn.execute(query).fetchall()
    except Exception as exc:
        raise ToolError(f"SQL error: {exc}") from exc
    finally:
        conn.close()
    if len(rows) == 1 and len(rows[0]) == 1:
        value = rows[0][0]
        result = "0" if value is None else str(round(value, 2) if isinstance(value, float) else value)
    else:
        result = json.dumps(rows, default=str)
    if output_path:
        _write_text(safe_path(output_path), result)
    return result[:2000]


@tool(
    "Filter rows of a CSV file where a column equals a value and write them as a JSON array.",
    {"input_path": _str("CSV file"), "column": _str("Column name"), "value": _str("Value to match"), "output_path": _str("JSON output file")},
)
def filter_csv(input_path: str, column: str, value: str, output_path: str, ctx: ToolContext) -> str:
    with safe_path(input_path, must_exist=True).open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get(column) == value]
    _write_text(safe_path(output_path), json.dumps(rows, indent=2))
    return f"{len(rows)} matching rows"


# --------------------------------------------------------------------- LLM tasks


@tool(
    "Send a text file's contents to the LLM with an instruction (e.g. 'extract the sender's email address') "
    "and write only the LLM's answer to the output file.",
    {"input_path": _str("Text file"), "instruction": _str("What to extract"), "output_path": _str("Where to write the answer")},
)
def llm_extract_from_text(input_path: str, instruction: str, output_path: str, ctx: ToolContext) -> str:
    text = safe_path(input_path, must_exist=True).read_text(encoding="utf-8", errors="replace")
    answer = ctx.llm.complete(
        f"{instruction}\n\n---\n{text}\n---",
        system="You extract information from documents. Reply with only the requested value, no explanation or formatting.",
    ).strip().strip("`").strip()
    _write_text(safe_path(output_path), answer)
    return f"Extracted: {answer[:200]}"


@tool(
    "OCR-style document extraction: send an image to a vision LLM with an instruction and write the extracted text. "
    "Set digits_only=true to keep only digits (e.g. for card or ID numbers written without spaces).",
    {
        "image_path": _str("Image file (png/jpg)"),
        "instruction": _str("What to read from the image"),
        "output_path": _str("Where to write the result"),
        "digits_only": {"type": "boolean", "description": "Strip everything except digits"},
    },
    required=["image_path", "instruction", "output_path"],
)
def ocr_extract_from_image(image_path: str, instruction: str, output_path: str, ctx: ToolContext, digits_only: bool = False) -> str:
    image = safe_path(image_path, must_exist=True)
    answer = ctx.llm.complete(
        instruction,
        system="You read text from images of documents generated for automated testing. Reply with only the requested text.",
        image_data_url=_image_data_url(image),
    ).strip()
    if digits_only:
        answer = "".join(ch for ch in answer if ch.isdigit())
    _write_text(safe_path(output_path), answer)
    return f"Extracted: {answer[:200]}"


@tool(
    "Semantic similarity search: embed each non-empty line of a file with an embedding model, find the most "
    "similar pair (cosine similarity) and write the two lines to the output file, one per line.",
    {"input_path": _str("File with one item per line"), "output_path": _str("Where to write the pair")},
)
def find_most_similar_pair(input_path: str, output_path: str, ctx: ToolContext) -> str:
    lines = [ln.strip() for ln in safe_path(input_path, must_exist=True).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ToolError("Need at least two lines to compare")
    vectors = np.array(ctx.llm.embed(lines), dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    i, j = np.unravel_index(int(similarity.argmax()), similarity.shape)
    pair = sorted([lines[i], lines[j]])
    _write_text(safe_path(output_path), "\n".join(pair) + "\n")
    return f"Most similar (cosine {similarity[i, j]:.3f}):\n{pair[0]}\n{pair[1]}"


# ------------------------------------------------------------------ misc tasks


def _download(url: str) -> bytes:
    if urlparse(url).scheme not in {"http", "https"}:
        raise ToolError("Only http(s) URLs are allowed")
    response = httpx.get(url, timeout=60, follow_redirects=True)
    response.raise_for_status()
    if len(response.content) > MAX_FETCH_BYTES * 4:
        raise ToolError("Download is larger than 20 MB")
    return response.content


def _read_source(source: str) -> bytes:
    """Read bytes from a URL or from a file inside the data directory."""
    if source.startswith(("http://", "https://")) or (not source.startswith("/") and "." in source.split("/")[0] and not safe_path(source).exists()):
        url = source if source.startswith("http") else f"https://{source}"
        return _download(url)
    return safe_path(source, must_exist=True).read_bytes()


@tool(
    "Send an HTTP request (GET, POST, ...) to an API with optional headers and JSON body, and save the response body "
    "to a file. Use this to fetch data from APIs or download files.",
    {
        "url": _str("http(s) URL (add https:// if the task omits it)"),
        "output_path": _str("Where to save the response body"),
        "method": _str("HTTP method, default GET"),
        "headers": {"type": "object", "description": "Request headers", "additionalProperties": {"type": "string"}},
        "json_body": {"type": "object", "description": "JSON body for POST/PUT"},
    },
    required=["url", "output_path"],
)
def http_request(url: str, output_path: str, ctx: ToolContext, method: str = "GET", headers: dict | None = None, json_body: dict | None = None) -> str:
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    if urlparse(url).scheme not in {"http", "https"}:
        raise ToolError("Only http(s) URLs are allowed")
    response = httpx.request(method.upper(), url, headers=headers or {}, json=json_body, timeout=60, follow_redirects=True)
    if len(response.content) > MAX_FETCH_BYTES * 4:
        raise ToolError("Response is larger than 20 MB")
    target = safe_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(response.content)
    return f"HTTP {response.status_code}; saved {len(response.content)} bytes to {target}. Preview: {response.text[:300]}"


@tool(
    "Scrape a web page: select elements with a CSS selector (e.g. '.author') and save their text, in page order, "
    "as a JSON array of strings.",
    {"url": _str("Page URL"), "css_selector": _str("CSS selector"), "output_path": _str("JSON output file")},
)
def scrape_web_page(url: str, css_selector: str, output_path: str, ctx: ToolContext) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_download(url if url.startswith("http") else f"https://{url}"), "html.parser")
    texts = [el.get_text(strip=True) for el in soup.select(css_selector)]
    _write_text(safe_path(output_path), json.dumps(texts, ensure_ascii=False))
    return f"Found {len(texts)} elements: {texts[:5]}"


@tool(
    "Run a SQL query with DuckDB over a CSV/Parquet file (URL or local path). The file is available as table `data`; "
    "headerless CSV columns are named column0, column1, ... A single value is written as plain text, otherwise JSON rows.",
    {"source": _str("CSV/Parquet URL or file path"), "query": _str("SQL using table `data`"), "output_path": _str("Where to write the result")},
)
def query_file_with_duckdb(source: str, query: str, output_path: str, ctx: ToolContext) -> str:
    import tempfile

    import duckdb

    suffix = ".parquet" if source.endswith(".parquet") else ".csv"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(_read_source(source))
        tmp.flush()
        con = duckdb.connect()
        reader = "read_parquet" if suffix == ".parquet" else "read_csv_auto"
        con.execute(f"CREATE TABLE data AS SELECT * FROM {reader}('{tmp.name}')")
        _lock_down_duckdb(con)  # the user's query may only see the in-memory `data` table
        try:
            rows = con.execute(query).fetchall()
        except Exception as exc:
            columns = [c[0] for c in con.execute("DESCRIBE data").fetchall()]
            raise ToolError(f"SQL error: {exc}. Columns are {columns}") from exc
    result = str(rows[0][0]) if len(rows) == 1 and len(rows[0]) == 1 else json.dumps(rows, default=str)
    _write_text(safe_path(output_path), result)
    return result[:2000]


@tool(
    "Clone a public Git repository into a folder inside the data directory, optionally write a file, and commit it.",
    {
        "repo_url": _str("Repository URL, e.g. https://github.com/octocat/Hello-World"),
        "target_dir": _str("Folder to clone into, e.g. /data/repo"),
        "file_path": _str("File to create/overwrite, relative to the repo root (optional)"),
        "file_content": _str("Content for that file (may be empty)"),
        "commit_message": _str("Commit message"),
    },
    required=["repo_url", "target_dir", "commit_message"],
)
def git_clone_and_commit(repo_url: str, target_dir: str, commit_message: str, ctx: ToolContext, file_path: str | None = None, file_content: str = "") -> str:
    if not repo_url.startswith(("https://", "http://")):
        repo_url = f"https://{repo_url}"
    target = safe_path(target_dir)
    if not (target / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target)], check=True, capture_output=True, text=True, timeout=180)
    git = ["git", "-C", str(target), "-c", "user.name=Task Agent", "-c", "user.email=agent@localhost"]
    if file_path:
        new_file = safe_path(target / file_path)
        if target not in new_file.parents:
            raise ToolError("file_path must stay inside the repository")
        _write_text(new_file, file_content)
        subprocess.run([*git, "add", str(new_file)], check=True, capture_output=True)
    proc = subprocess.run([*git, "commit", "--allow-empty", "-m", commit_message], capture_output=True, text=True)
    if proc.returncode != 0:
        raise ToolError(f"git commit failed: {proc.stderr[-300:]}")
    return proc.stdout.strip()[:300]


@tool(
    "Transcribe an audio file (URL or path) to text and save the transcript. Uses Google Gemini if a Gemini API key is "
    "provided in the task, otherwise the configured OpenAI-compatible speech-to-text model.",
    {
        "source": _str("Audio URL or file path"),
        "output_path": _str("Where to save the transcript"),
        "gemini_api_key": _str("Gemini API key, only if the task gives one"),
        "gemini_model": _str("Gemini model name if the task names one, e.g. gemini-1.5-flash-8b"),
    },
    required=["source", "output_path"],
)
def transcribe_audio(source: str, output_path: str, ctx: ToolContext, gemini_api_key: str | None = None, gemini_model: str = "gemini-1.5-flash") -> str:
    audio = _read_source(source)
    name = Path(urlparse(source).path).name or "audio.mp3"
    mime = mimetypes.guess_type(name)[0] or "audio/mpeg"
    if gemini_api_key:
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent",
            headers={"X-Goog-API-Key": gemini_api_key},
            json={"contents": [{"role": "user", "parts": [
                {"inline_data": {"mime_type": mime, "data": base64.b64encode(audio).decode()}},
                {"text": "Transcribe this"},
            ]}]},
            timeout=180,
        )
        response.raise_for_status()
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    else:
        text = ctx.llm.transcribe(audio, name)
    _write_text(safe_path(output_path), text.strip())
    return f"Transcript: {text[:300]}"


@tool(
    "Convert Markdown (a file path or a URL) to HTML.",
    {"input_path": _str("Markdown file path or URL"), "output_path": _str("HTML output file")},
)
def markdown_to_html(input_path: str, output_path: str, ctx: ToolContext) -> str:
    import markdown

    html = markdown.markdown(_read_source(input_path).decode("utf-8", errors="replace"), extensions=["tables", "fenced_code"])
    _write_text(safe_path(output_path), html)
    return f"Wrote {len(html)} characters of HTML"


@tool(
    "Resize and/or compress an image (file path or URL). Give exact width and height, or only width to keep the "
    "aspect ratio. Quality applies to JPEG/WebP output.",
    {
        "input_path": _str("Image file path or URL"),
        "output_path": _str("Output image file"),
        "width": {"type": "integer", "description": "Target width in pixels"},
        "height": {"type": "integer", "description": "Target height in pixels (optional)"},
        "quality": {"type": "integer", "description": "1-95, for JPEG/WebP output"},
    },
    required=["input_path", "output_path"],
)
def resize_image(input_path: str, output_path: str, ctx: ToolContext, width: int | None = None, height: int | None = None, quality: int = 85) -> str:
    import io

    from PIL import Image

    with Image.open(io.BytesIO(_read_source(input_path))) as img:
        if width and height:
            img = img.resize((width, height))
        elif width:
            img = img.resize((width, round(img.height * width / img.width)))
        target = safe_path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() in {".jpg", ".jpeg"} and img.mode != "RGB":
            img = img.convert("RGB")
        img.save(target, quality=quality)
        return f"Saved {img.width}x{img.height} image to {target}"
