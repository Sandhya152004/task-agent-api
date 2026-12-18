import pytest

from task_agent.sandbox import SandboxError, safe_path


def test_relative_and_absolute_paths_resolve_inside(data_dir):
    assert safe_path("dates.txt") == data_dir / "dates.txt"
    assert safe_path(str(data_dir / "dates.txt")) == data_dir / "dates.txt"


@pytest.mark.parametrize("bad", ["/etc/passwd", "../secret.txt", "logs/../../x", "/"])
def test_paths_outside_data_dir_are_blocked(data_dir, bad):
    with pytest.raises(SandboxError):
        safe_path(bad)


def test_symlink_escape_is_blocked(data_dir, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (data_dir / "link.txt").symlink_to(outside)
    with pytest.raises(SandboxError):
        safe_path("link.txt")


# --- SQL must not become a way around the sandbox ---------------------------------------

from conftest import FakeLLM  # noqa: E402
from task_agent.tools import ToolContext, ToolError, call_tool  # noqa: E402

CTX = ToolContext(llm=FakeLLM())


@pytest.fixture()
def outside(tmp_path):
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "secret.csv").write_text("secret\ntop-secret-value\n")
    return folder


@pytest.mark.parametrize("query", [
    "SELECT * FROM read_csv('{outside}/secret.csv')",
    "COPY data TO '{outside}/leak.csv'",
    "SET enable_external_access = true",
])
def test_duckdb_file_query_cannot_touch_outside_files(data_dir, outside, query):
    (data_dir / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ToolError):
        call_tool("query_file_with_duckdb", {"source": "x.csv", "query": query.format(outside=outside), "output_path": "o.txt"}, CTX)
    assert not (outside / "leak.csv").exists()


def test_duckdb_file_query_still_works(data_dir):
    (data_dir / "x.csv").write_text("a,b\n1,2\n3,4\n")
    assert call_tool("query_file_with_duckdb", {"source": "x.csv", "query": "SELECT SUM(b) FROM data", "output_path": "o.txt"}, CTX) == "6"


@pytest.mark.parametrize("query", [
    "SELECT * FROM read_csv('{outside}/secret.csv')",
    "COPY (SELECT 1) TO '{outside}/leak.csv'",
])
def test_duckdb_database_cannot_touch_outside_files(data_dir, outside, query):
    import duckdb

    duckdb.connect(str(data_dir / "t.duckdb")).execute("CREATE TABLE t AS SELECT 1 AS a").close()
    with pytest.raises(ToolError):
        call_tool("query_database", {"db_path": "t.duckdb", "query": query.format(outside=outside)}, CTX)
    assert not (outside / "leak.csv").exists()
    assert call_tool("query_database", {"db_path": "t.duckdb", "query": "SELECT a FROM t"}, CTX) == "1"


def test_sqlite_attach_is_blocked(data_dir, outside):
    with pytest.raises(ToolError):
        call_tool("query_database", {"db_path": "ticket-sales.db", "query": f"ATTACH DATABASE '{outside}/new.db' AS x"}, CTX)
    assert not (outside / "new.db").exists()
