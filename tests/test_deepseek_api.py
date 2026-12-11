import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from gagc import api_smoke, claude_code_backend as backend, tools
from gagc.agent import _build_model
from gagc.api_diagnostics import api_failure


def test_model_configuration(monkeypatch):
    monkeypatch.setenv("GAGC_LLM_MAX_TOKENS", "4096")
    module = types.SimpleNamespace(ChatOpenAI=Mock(side_effect=lambda **kwargs: kwargs))
    module.ChatOpenAI.model_fields = {"use_responses_api": object()}
    monkeypatch.setitem(sys.modules, "langchain_openai", module)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-deepseek-secret")
    model = _build_model("deepseek", None, None, None)
    assert model["model"] == "deepseek-flash"
    assert model["base_url"] == "https://api.deepseek.com"
    assert model["extra_body"] == {"thinking": {"type": "disabled"}, "max_tokens": 4096}
    assert model["use_responses_api"] is False
    assert "max_tokens" not in model
    assert model["api_key"] == "mock-deepseek-secret"
    other = _build_model("deepseek", "deepseek-v4-pro", None, "https://example.invalid",
                         timeout=12, max_retries=0)
    assert (other["model"], other["base_url"], other["timeout"], other["max_retries"]) == (
        "deepseek-v4-pro", "https://example.invalid", 12, 0
    )
    monkeypatch.setenv("VOLCENGINE_API_KEY", "mock-volcengine-secret")
    model = _build_model("volcengine", "glm-5.2", None, None)
    assert model["model"] == "glm-5.2"
    assert model["api_key"] == "mock-volcengine-secret"
    assert "extra_body" not in model


def test_smoke_replays_unmodified_assistant_messages_and_tool_ids(monkeypatch):
    core = types.ModuleType("langchain_core")
    messages = types.ModuleType("langchain_core.messages")
    messages.HumanMessage = messages.ToolMessage = types.SimpleNamespace
    monkeypatch.setitem(sys.modules, "langchain_core", core)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    first, second = [
        types.SimpleNamespace(
            tool_calls=[{"name": "read_probe", "id": f"call_{i}"}],
            additional_kwargs={"mock_metadata": i},
        )
        for i in (1, 2)
    ]
    history = []
    model = Mock()
    forced = Mock()
    final = Mock()
    model.bind_tools.side_effect = [forced, final]

    def reply(thread):
        history.append(thread[:])
        return [first, second][len(history) - 1]

    forced.invoke.side_effect = reply
    final.invoke.side_effect = lambda thread: (
        history.append(thread[:]) or
        types.SimpleNamespace(tool_calls=[], content=f"{thread[2].content} {thread[4].content}")
    )
    api_smoke.check_tools(model)
    assert [len(thread) for thread in history] == [1, 3, 5]
    assert history[2][1] is first and history[2][3] is second
    assert [history[2][i].tool_call_id for i in (2, 4)] == ["call_1", "call_2"]


def test_chatopenai_serializes_deepseek_tool_history_without_network(monkeypatch):
    monkeypatch.setenv("GAGC_LLM_MAX_TOKENS", "4096")
    httpx = pytest.importorskip("httpx")
    langchain_openai = pytest.importorskip("langchain_openai")
    chat_openai = langchain_openai.ChatOpenAI
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.path == "/chat/completions"
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["max_tokens"] == 4096 and "max_completion_tokens" not in payload
        turns = payload["messages"]
        index = len(requests)
        if index <= 2:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"probe_{index}", "type": "function",
                "function": {"name": "read_probe", "arguments": "{}"},
            }]}
            finish_reason = "tool_calls"
        else:
            assert payload["tool_choice"] == "none"
            message = {"role": "assistant", "content": f"{turns[2]['content']} {turns[4]['content']}"}
            finish_reason = "stop"
        for i in range(1, index):
            assert turns[2*i-1]["tool_calls"][0]["id"] == turns[2*i]["tool_call_id"] == f"probe_{i}"
        return httpx.Response(200, json={
            "id": "mock", "object": "chat.completion", "created": 1, "model": "deepseek-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def factory(**kwargs):
            return chat_openai(http_client=client, **kwargs)

        factory.model_fields = chat_openai.model_fields
        monkeypatch.setattr(langchain_openai, "ChatOpenAI", factory)
        model = _build_model("deepseek", None, "mock-deepseek-secret", None, max_retries=0)
        api_smoke.check_tools(model)
    assert len(requests) == 3


@pytest.mark.parametrize(("status", "category"), [(401, "authentication"), (429, "rate_limit"), (504, "timeout")])
def test_sdk_status_logs_without_response_body(status, category, capsys):
    def fail():
        exc = RuntimeError("this response contains a credential")
        exc.status_code = status
        raise exc

    assert not api_smoke._report("mock", fail)
    log = capsys.readouterr().out
    assert "credential" not in log
    assert json.loads(log)["category"] == category
    assert api_failure(TimeoutError())["category"] == "timeout"


@pytest.mark.parametrize(("error", "category"), [("401", "authentication"), ("429", "rate_limit"), ("timeout", "timeout")])
def test_claude_error_classification_and_env(tmp_path, monkeypatch, error, category):
    credential = "mock-provider-credential"
    env = {
        "ANTHROPIC_AUTH_TOKEN": credential, "ANTHROPIC_BASE_URL": "https://api.deepseek.com/anthropic",
        "ANTHROPIC_MODEL": "deepseek-flash", "GAGC_CLAUDE_MODEL": "deepseek-v4-pro",
        "CONDA_PREFIX": str(tmp_path), "CUDA_VISIBLE_DEVICES": "1",
    }
    train = tmp_path / "train.py"
    train.write_text("pass\n", encoding="utf-8")

    def run(command, cwd, child_env, prompt, timeout):
        assert child_env == env and cwd == str(tmp_path)
        assert command[-2:] == ["--model", "deepseek-v4-pro"]
        assert "--output-format" in command and str(api_smoke.sys.executable) in prompt
        assert credential not in prompt and credential not in command
        if error == "timeout":
            raise subprocess.TimeoutExpired(command, timeout, stderr=f"Bearer {credential}".encode())
        return subprocess.CompletedProcess(command, 0, json.dumps({
            "is_error": True, "result": f"API error {error}: {credential}",
        }), "")

    monkeypatch.setattr(backend, "_run_claude_subprocess", run)
    result = backend.run_claude_code_trial(
        trial_dir=str(tmp_path), train_path=str(train), predict_path=str(tmp_path / "predict.py"),
        spec_data={"claude_attempts": 1}, env=env, hard_timeout=10,
        benchmark_mode="amazon_reviews", validation_callback=lambda: None,
    )
    assert not result.success and result.attempts[0].api_failure == category
    assert credential not in json.dumps(result.to_log_dict())
    log = tmp_path / ".gagc_claude" / "attempts.json"
    assert credential not in log.read_text(encoding="utf-8")


def test_two_gpu_waves_keep_one_group_order_and_slot_env(tmp_path, monkeypatch):
    import threading

    incumbent = tmp_path / "best.py"
    incumbent.write_text("incumbent\n", encoding="utf-8")
    monkeypatch.setattr(tools, "_SERVER_CONFIG", tools.ServerConfig(num_gpus=2, gpu_ids=[0, 1]))
    monkeypatch.setattr(tools, "_BENCHMARK_MODE", "amazon_reviews")
    monkeypatch.setattr(tools, "_LOGS_ROOT", str(tmp_path / "logs"))
    barrier = threading.Barrier(2)
    completed = set()
    active = set()
    lock = threading.Lock()

    def run(spec_json, script_path, timeout_multiplier, slot_id):
        spec = json.loads(spec_json)
        trial_id = spec["trial_id"]
        assert Path(script_path).read_text(encoding="utf-8") == "incumbent\n"
        gpu = tools._trial_runtime_env(slot_id)[0]["CUDA_VISIBLE_DEVICES"]
        assert (slot_id, gpu) == (trial_id % 2, str(trial_id % 2))
        with lock:
            assert gpu not in active
            if trial_id >= 2:
                assert {0, 1} <= completed
            active.add(gpu)
        barrier.wait(timeout=5)
        with lock:
            active.remove(gpu)
            completed.add(trial_id)
        return json.dumps({"spec": spec, "wall_time_secs": trial_id + 1})

    monkeypatch.setattr(tools, "execute_trial", run)
    specs = [{"dimension": arm} for arm in ("tune_lr", "tune_dropout", "tune_num_heads", "tune_num_layers")]
    results = json.loads(tools.execute_trial_group(json.dumps(specs), str(incumbent)))
    assert [result["trial_id"] for result in results] == [0, 1, 2, 3]
    assert {result["group_size"] for result in results} == {4}
    assert len({result["trial_group_id"] for result in results}) == 1
    assert tools._trial_group_wall_time_secs(results)[0] == 10


def test_validation_uses_same_device_in_subprocess(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tools, "_TEST_DIR", str(tmp_path))
    env = {"CUDA_VISIBLE_DEVICES": "1"}
    raw_result = {"score": 0.4, "per_dataset": {"A": {"HR@10": 0.4}}}
    spy = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(raw_result), ""))
    monkeypatch.setattr(tools.subprocess, "run", spy)
    predict = tmp_path / "predict.py"
    predict.touch()
    assert tools._run_benchmark_eval(str(predict), "", env, 10) == (0.4, [0.4], raw_result["per_dataset"])
    assert spy.call_args.kwargs["env"] == env
    assert json.loads(spy.call_args.kwargs["input"])["mode"] == "val"


def test_smoke_requires_explicit_live_flag(monkeypatch):
    build = Mock(side_effect=AssertionError("must not contact API"))
    monkeypatch.setattr(api_smoke, "_build_model", build)
    with pytest.raises(SystemExit) as exc:
        api_smoke.main([])
    assert exc.value.code == 2
    build.assert_not_called()


def test_concurrent_claude_probe_passes_same_auth_and_separate_gpu_env(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(2)
    env = {
        **os.environ, "ANTHROPIC_AUTH_TOKEN": "mock-auth",
        "CONDA_PREFIX": str(Path(sys.executable).parent), "GAGC_CLAUDE_MODEL": "deepseek-flash",
    }

    def mock_cli(command, cwd, child_env, prompt, timeout):
        assert child_env["ANTHROPIC_AUTH_TOKEN"] == "mock-auth"
        assert child_env["CUDA_VISIBLE_DEVICES"] == child_env["GAGC_SLOT_ID"]
        barrier.wait(timeout=5)
        script = Path(cwd) / "train.py"
        marker = re.search(r"replace only BEFORE with ([\da-f]+)", prompt)[1]
        script.write_text(script.read_text(encoding="utf-8").replace("BEFORE", marker), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-B", str(script)], cwd=cwd, env=child_env,
                              text=True, capture_output=True, check=True, timeout=5)
        log_dir = Path(cwd) / ".gagc_claude"
        (log_dir / "train_stdout.log").write_text(proc.stdout, encoding="utf-8")
        (log_dir / "train_returncode.txt").write_text("0", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, '{"is_error": false}', "")

    monkeypatch.setattr(backend, "_run_claude_subprocess", mock_cli)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(api_smoke.check_claude_edit, env, 10, 0, "0")
        right = pool.submit(api_smoke.check_claude_edit, env, 10, 1, "1")
        left.result()
        right.result()
