"""Each tool is checked against the same expected answers the course evaluator uses."""

import json
import shutil
import sqlite3

import pytest
from dateutil.parser import parse

import datagen
from conftest import EMAIL, FakeLLM
from task_agent.tools import ToolContext, ToolError, call_tool

CTX = ToolContext(llm=FakeLLM())


def run(name, ctx=CTX, **args):
    return call_tool(name, args, ctx)


def test_count_weekday(data_dir):
    run("count_weekday", input_path="datefile.txt", weekday="Wednesday", output_path="dates-wednesdays.txt")
    expected = sum(1 for d in datagen.get_dates(EMAIL) if parse(d).weekday() == 2)
    assert (data_dir / "dates-wednesdays.txt").read_text() == str(expected)


def test_sort_contacts(data_dir):
    run("sort_json_array", input_path="people.json", sort_keys=["last_name", "first_name"], output_path="contacts-sorted.json")
    expected = sorted(datagen.get_contacts(EMAIL), key=lambda c: (c["last_name"], c["first_name"]))
    assert json.loads((data_dir / "contacts-sorted.json").read_text()) == expected


def test_recent_log_first_lines(data_dir):
    run("first_lines_of_recent_files", directory="logs", extension=".log", count=10, output_path="logs-recent.txt")
    files = sorted(datagen.get_logs(EMAIL), key=lambda f: f[0])
    expected = "".join(f[1].split("\n")[0] + "\n" for f in files[:10])
    assert (data_dir / "logs-recent.txt").read_text().strip() == expected.strip()


def test_markdown_index(data_dir):
    run("index_markdown_titles", directory="docs", output_path="docs/index.json")
    expected = {}
    for folder, name, text in datagen.get_docs(EMAIL):
        expected[f"{folder}/{name}.md"] = next(l[2:].strip() for l in text.split("\n") if l.startswith("# "))
    assert json.loads((data_dir / "docs" / "index.json").read_text()) == expected


def test_gold_ticket_sales(data_dir):
    run("query_database", db_path="ticket-sales.db", query="SELECT SUM(units * price) FROM tickets WHERE type = 'Gold'", output_path="ticket-sales-gold.txt")
    expected = sum(r[1] * r[2] for r in datagen.get_tickets(EMAIL) if r[0].lower() == "gold")
    assert abs(float((data_dir / "ticket-sales-gold.txt").read_text()) - expected) < 0.1


def test_database_is_read_only(data_dir):
    with pytest.raises(ToolError):
        run("query_database", db_path="ticket-sales.db", query="DELETE FROM tickets")
    assert sqlite3.connect(data_dir / "ticket-sales.db").execute("SELECT COUNT(*) FROM tickets").fetchone()[0] > 0


def test_llm_text_extraction_writes_clean_answer(data_dir):
    ctx = ToolContext(llm=FakeLLM(completion="  sender@example.com \n"))
    run("llm_extract_from_text", ctx, input_path="mail.txt", instruction="Extract the sender's email", output_path="email-sender.txt")
    assert (data_dir / "email-sender.txt").read_text() == "sender@example.com"


def test_ocr_digits_only(data_dir):
    ctx = ToolContext(llm=FakeLLM(completion="4026 3999 1234 5678"))
    run("ocr_extract_from_image", ctx, image_path="card.jpg", instruction="Read the card number", output_path="credit-card.txt", digits_only=True)
    assert (data_dir / "credit-card.txt").read_text() == "4026399912345678"


def test_most_similar_pair(data_dir):
    (data_dir / "c.txt").write_text("the cat sat on the mat\nstock prices fell today\nthe cat sat on a mat\nrain is expected\n")
    run("find_most_similar_pair", input_path="c.txt", output_path="c-similar.txt")
    assert (data_dir / "c-similar.txt").read_text() == "the cat sat on a mat\nthe cat sat on the mat\n"


def test_markdown_to_html(data_dir):
    (data_dir / "n.md").write_text("# Title\n\nSome **bold** text")
    run("markdown_to_html", input_path="n.md", output_path="n.html")
    assert "<h1>Title</h1>" in (data_dir / "n.html").read_text()


def test_resize_image_keeps_aspect_ratio(data_dir):
    from PIL import Image

    run("resize_image", input_path="card.jpg", output_path="small.jpg", width=200)
    assert Image.open(data_dir / "small.jpg").width == 200


def test_resize_image_exact_size(data_dir):
    from PIL import Image

    run("resize_image", input_path="card.jpg", output_path="tiny.png", width=50, height=50)
    assert Image.open(data_dir / "tiny.png").size == (50, 50)


def test_duckdb_on_headerless_csv(data_dir):
    (data_dir / "iris.csv").write_text("5.1,3.5,1.4,0.2,Iris-setosa\n6.3,3.3,6.0,2.5,Iris-virginica\n5.8,2.7,5.1,1.9,Iris-virginica\n")
    run("query_file_with_duckdb", source="iris.csv", query="SELECT COUNT(*) FROM data WHERE column4 = 'Iris-virginica'", output_path="n.txt")
    assert (data_dir / "n.txt").read_text() == "2"


def test_scrape_web_page(data_dir, monkeypatch):
    import task_agent.tools as tools

    html = b'<div><small class="author">Ada</small><p>x</p><small class="author">Alan</small></div>'
    monkeypatch.setattr(tools, "_download", lambda url: html)
    run("scrape_web_page", url="https://example.com", css_selector=".author", output_path="authors.json")
    assert json.loads((data_dir / "authors.json").read_text()) == ["Ada", "Alan"]


def test_git_commit_inside_data_dir(data_dir):
    import subprocess

    repo = data_dir / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    run("git_clone_and_commit", repo_url="https://github.com/octocat/Hello-World", target_dir="repo", file_path=".gitignore", file_content="", commit_message="Empty .gitignore by me")
    log = subprocess.run(["git", "-C", str(repo), "log", "--oneline"], capture_output=True, text=True).stdout
    assert "Empty .gitignore by me" in log


def test_script_host_allowlist(data_dir):
    with pytest.raises(ToolError):
        run("run_script_from_url", url="https://evil.example.com/x.py", args=[])


@pytest.mark.skipif(not shutil.which("npx"), reason="Node.js not installed")
def test_prettier_matches_reference(data_dir):
    import subprocess

    original = (data_dir / "format.md").read_text()
    expected = subprocess.run(["npx", "--yes", "prettier@3.4.2", "--stdin-filepath", "format.md"], input=original, capture_output=True, text=True, check=True).stdout
    run("format_with_prettier", path="format.md", prettier_version="prettier@3.4.2")
    assert (data_dir / "format.md").read_text() == expected
