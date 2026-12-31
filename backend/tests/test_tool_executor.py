from backend.generation.tool_executor import ToolCall, ToolExecutor, make_platform_kb_tool


def _plan(*calls):
    return lambda query, results: calls[len(results)] if len(results) < len(calls) else None


def test_success():
    ex = ToolExecutor({"echo": lambda text: text})
    report = ex.run("q", _plan(ToolCall("echo", {"text": "hi"})))
    assert report.stop_reason == "completed"
    assert report.results[0].output == "hi"


def test_unknown_tool_is_rejected():
    report = ToolExecutor({}).run("q", _plan(ToolCall("delete_user")))
    assert report.stop_reason == "tool_failed"
    assert report.results[0].error_code == "UNKNOWN_TOOL"


def test_tool_failure_does_not_leak_message():
    def boom():
        raise RuntimeError("secret-key")

    report = ToolExecutor({"boom": boom}).run("q", _plan(ToolCall("boom")))
    assert report.results[0].error_code == "TOOL_FAILED"
    assert "secret-key" not in repr(report)


def test_step_limit():
    ex = ToolExecutor({"noop": lambda: None}, max_steps=2)
    report = ex.run("q", lambda query, results: ToolCall("noop"))
    assert report.stop_reason == "max_steps"
    assert len(report.results) == 2


def test_planner_failure():
    def bad_planner(query, results):
        raise ValueError("bad plan")

    assert ToolExecutor({}).run("q", bad_planner).stop_reason == "planner_failed"


def test_kb_tool_fixes_scope_and_auth():
    seen = {}

    class FakeOrchestrator:
        def run(self, query, **kwargs):
            seen.update(kwargs, query=query)
            return "answer"

    ex = ToolExecutor({"kb": make_platform_kb_tool(FakeOrchestrator())})
    assert ex.execute(ToolCall("kb", {"query": "tasks?"})).output == "answer"
    assert seen == {"query": "tasks?", "auth_context": None, "requested_scope": "platform_knowledge_base"}

    forged = ex.execute(ToolCall("kb", {"query": "x", "auth_context": "admin"}))
    assert forged.error_code == "TOOL_FAILED"
