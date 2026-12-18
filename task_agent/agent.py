"""The agent loop: plain-English task -> LLM function calls -> tool results -> final answer."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import get_settings
from .llm import LLMClient
from .sandbox import SandboxError
from .tools import ToolContext, call_tool, tool_schemas

log = logging.getLogger("task_agent")

SYSTEM_PROMPT = """You are an automation agent for a data-operations team.
You complete the user's task by calling the provided tools. Rules:
- All files live under {data_dir}. Never try to read or write outside it.
- Never delete data. Databases are read-only.
- Prefer one specialised tool over many generic ones. Inspect a file with read_file only if you need to.
- Use exact input/output paths from the task. Tasks may be written in any language.
- Write outputs exactly as requested (e.g. "just the number" means only the number).
- If a task asks you to run a server or shell command, get the same result with your tools instead
  (e.g. query the database directly). You cannot run arbitrary shell commands.
- When the task is done, reply with one short sentence describing what you did."""


class TaskRejected(ValueError):
    """The task could not be understood or was blocked by the security policy."""


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    result: str
    duration_ms: int


@dataclass
class AgentResult:
    task: str
    answer: str
    steps: list[Step] = field(default_factory=list)
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    def __init__(self, llm: LLMClient | None = None, max_steps: int | None = None):
        self.llm = llm or LLMClient()
        self.max_steps = max_steps or get_settings().max_agent_steps

    def run(self, task: str) -> AgentResult:
        started = time.perf_counter()
        settings = get_settings()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(data_dir=settings.data_dir)},
            {"role": "user", "content": task},
        ]
        ctx = ToolContext(llm=self.llm)
        steps: list[Step] = []
        answer = ""

        for _ in range(self.max_steps):
            message = self.llm.chat(messages, tools=tool_schemas())
            tool_calls = message.get("tool_calls") or []
            messages.append({"role": "assistant", "content": message.get("content"), **({"tool_calls": tool_calls} if tool_calls else {})})
            if not tool_calls:
                answer = (message.get("content") or "").strip()
                break
            for call in tool_calls:
                steps.append(self._execute(call, ctx))
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": steps[-1].result[:4000]})
        else:
            answer = "Stopped after reaching the maximum number of steps."

        if not steps:
            raise TaskRejected(answer or "The agent could not work out how to do this task.")
        if all(not s.ok and s.result.startswith("Access denied") for s in steps):
            raise TaskRejected(steps[-1].result)

        result = AgentResult(task, answer or "Done.", steps, int((time.perf_counter() - started) * 1000))
        log.info("task done in %d ms using %s", result.duration_ms, [s.tool for s in steps])
        return result

    def _execute(self, call: dict[str, Any], ctx: ToolContext) -> Step:
        name = call.get("function", {}).get("name", "")
        started = time.perf_counter()
        try:
            arguments = json.loads(call.get("function", {}).get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        try:
            result, ok = call_tool(name, arguments, ctx), True
        except SandboxError as exc:
            result, ok = str(exc), False
        except Exception as exc:  # report the error to the LLM so it can try another approach
            result, ok = f"Error: {type(exc).__name__}: {exc}", False
        step = Step(name, arguments, ok, str(result), int((time.perf_counter() - started) * 1000))
        log.info("tool %s(%s) -> %s", name, json.dumps(arguments)[:200], "ok" if ok else step.result[:200])
        return step
