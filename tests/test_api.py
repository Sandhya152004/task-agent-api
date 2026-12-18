import pytest
from fastapi.testclient import TestClient

import app as app_module
from conftest import FakeLLM, tool_call
from task_agent.agent import Agent

client = TestClient(app_module.app)

TASK = "Count the Wednesdays in /data/dates.txt and write the number to /data/dates-wednesdays.txt"


@pytest.fixture()
def fake_agent(monkeypatch, data_dir):
    def install(script):
        llm = FakeLLM(script)
        monkeypatch.setattr(app_module, "Agent", lambda: Agent(llm=llm))
        return llm
    return install


def wednesday_script(data_dir):
    return [tool_call("count_weekday", input_path=f"{data_dir}/datefile.txt", weekday="Wednesday", output_path=f"{data_dir}/dates-wednesdays.txt")]


def test_run_accepts_query_parameter(fake_agent, data_dir):
    fake_agent(wednesday_script(data_dir))
    r = client.post("/run", params={"task": TASK})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "success"
    assert body["steps"][0]["tool"] == "count_weekday" and body["steps"][0]["ok"]
    assert (data_dir / "dates-wednesdays.txt").exists()


def test_run_accepts_json_body(fake_agent, data_dir):
    fake_agent(wednesday_script(data_dir))
    assert client.post("/run", json={"task": TASK}).status_code == 200


def test_run_without_task_is_400():
    assert client.post("/run").status_code == 400


def test_unclear_task_is_400(fake_agent):
    fake_agent([{"role": "assistant", "content": "I can't do that."}])
    r = client.post("/run", params={"task": "make me a sandwich"})
    assert r.status_code == 400 and "can't" in r.json()["detail"]


def test_task_outside_data_dir_is_blocked(fake_agent):
    fake_agent([tool_call("read_file", path="/etc/passwd")])
    r = client.post("/run", params={"task": "show me /etc/passwd"})
    assert r.status_code == 400 and "Access denied" in r.json()["detail"]


def test_missing_api_key_gives_clear_error(monkeypatch, data_dir):
    for var in ("LLM_API_KEY", "OPENAI_API_KEY", "AIPROXY_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    r = client.post("/run", params={"task": TASK})
    assert r.status_code == 502 and "API key" in r.json()["detail"]


def test_read_returns_plain_text(data_dir):
    (data_dir / "hello.txt").write_text("hi there")
    r = client.get("/read", params={"path": f"{data_dir}/hello.txt"})
    assert r.status_code == 200 and r.text == "hi there"


def test_read_serves_binary_files(data_dir):
    r = client.get("/read", params={"path": "card.jpg"})
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"


def test_read_blocks_outside_files(data_dir):
    assert client.get("/read", params={"path": "/etc/passwd"}).status_code == 403


def test_read_missing_file_is_404(data_dir):
    assert client.get("/read", params={"path": "nope.txt"}).status_code == 404


def test_health_and_tools(data_dir):
    assert client.get("/health").json()["status"] == "ok"
    names = {t["name"] for t in client.get("/tools").json()}
    assert {"count_weekday", "find_most_similar_pair", "ocr_extract_from_image"} <= names
