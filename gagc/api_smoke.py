"""在 AutoDL 手动运行的 API 冒烟检查。默认要求显式同意发起真实请求。"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from gagc.agent import _build_model
from gagc.api_diagnostics import api_failure, claude_api_failure
from gagc.claude_code_backend import (
    _run_claude_subprocess,
    claude_backend_enabled,
    run_claude_code_trial,
)


class SmokeFailure(Exception):
    def __init__(self, category: str):
        self.category = category


def _check(condition, category: str) -> None:
    if not condition:
        raise SmokeFailure(category)


def check_single(model) -> None:
    result = model.invoke("Reply exactly RECHARNESS_OK.")
    _check("RECHARNESS_OK" in str(result.content), "unexpected_response")


def check_tools(model) -> None:
    from langchain_core.messages import HumanMessage, ToolMessage

    def read_probe() -> str:
        """Read the next value of the local smoke-test probe."""
        return secrets.token_hex(4)

    tools = [read_probe]
    forced = model.bind_tools(tools, tool_choice="read_probe")
    messages = [HumanMessage(
        content="Call read_probe twice, each time in a separate assistant turn. "
        "After receiving the two tool results, reply with both values."
    )]
    values = []
    for _ in range(2):
        response = forced.invoke(messages)
        _check(len(response.tool_calls) == 1, "missing_tool_call")
        call = response.tool_calls[0]
        _check(call["name"] == "read_probe" and call.get("id"), "invalid_tool_call")
        value = read_probe()
        values.append(value)
        # 保留原 AIMessage 和 tool_call ID，按原顺序追加工具结果。
        messages.extend([response, ToolMessage(content=value, tool_call_id=call["id"])])
    result = model.bind_tools(tools, tool_choice="none").invoke(messages)
    _check(not result.tool_calls and all(value in str(result.content) for value in values),
           "tool_results_not_acknowledged")


def _claude_env() -> dict[str, str]:
    env = os.environ.copy()
    _check(claude_backend_enabled(), "claude_backend_disabled")
    _check(env.get("ANTHROPIC_BASE_URL", "").rstrip("/") == "https://api.deepseek.com/anthropic",
           "expected_deepseek_anthropic_endpoint")
    for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL", "GAGC_CLAUDE_MODEL", "CONDA_PREFIX"):
        _check(env.get(name), f"missing_{name}")
    _check(Path(sys.executable).resolve().is_relative_to(Path(env["CONDA_PREFIX"]).resolve()),
           "python_outside_conda_environment")
    env.pop("ANTHROPIC_API_KEY", None)
    env["DISABLE_AUTOUPDATER"] = "1"
    return env


def check_claude_json(env: dict[str, str], timeout: float) -> None:
    with TemporaryDirectory(prefix="recharness-api-json-") as directory:
        proc = _run_claude_subprocess(
            [env.get("GAGC_CLAUDE_BIN") or "claude", "-p", "--output-format", "json",
             "--model", env["GAGC_CLAUDE_MODEL"]],
            directory, env, "Reply exactly RECHARNESS_OK. Do not use tools.", timeout,
        )
    category = claude_api_failure(proc.stdout, proc.stderr)
    _check(proc.returncode == 0, category or "claude_nonzero_exit")
    try:
        result = json.loads(proc.stdout)
    except ValueError:
        raise SmokeFailure("invalid_claude_json") from None
    _check(isinstance(result, dict) and not result.get("is_error"), category or "claude_json_error")
    _check("RECHARNESS_OK" in str(result.get("result")), "unexpected_claude_result")


def check_claude_edit(env: dict[str, str], timeout: float, slot: int, gpu: str) -> None:
    # 探针只读取环境变量并打印结果。
    marker = secrets.token_hex(6)
    child_env = {**env, "CUDA_VISIBLE_DEVICES": gpu, "GAGC_SLOT_ID": str(slot)}
    original = (
        "import json, os, sys\n"
        "MARKER = 'BEFORE'\n"
        "print(json.dumps({'marker': MARKER, 'python': sys.executable, "
        "'conda': os.getenv('CONDA_PREFIX'), 'cuda': os.getenv('CUDA_VISIBLE_DEVICES'), "
        "'slot': os.getenv('GAGC_SLOT_ID')}))\n"
    )
    expected = original.replace("'BEFORE'", repr(marker))
    with TemporaryDirectory(prefix=f"recharness-api-edit-{slot}-") as directory:
        train = Path(directory) / "train.py"
        train.write_text(original, encoding="utf-8")
        result = run_claude_code_trial(
            trial_dir=directory, train_path=str(train), predict_path=str(train.with_name("predict.py")),
            spec_data={
                "implementation_prompt": (
                    f"Use Read to inspect train.py. With Edit replace only BEFORE with {marker}. "
                    "Then execute the required training command, which only prints diagnostics."
                ),
                "allowed_files": ["train.py"],
                "claude_allowed_tools": "Read Edit Bash",
                "claude_attempts": 1,
            },
            env=child_env, hard_timeout=timeout, benchmark_mode="amazon_reviews",
            validation_callback=lambda: (
                None if train.read_text(encoding="utf-8") == expected else "unexpected_source_edit"
            ),
        )
        failure = result.attempts[-1].api_failure if result.attempts else None
        _check(result.success, failure or "claude_edit_or_execute_failed")
        try:
            probe = json.loads(result.train_stdout)
        except ValueError:
            raise SmokeFailure("invalid_probe_json") from None
        _check(probe["marker"] == marker, "modified_file_not_executed")
        _check(probe["cuda"] == gpu and probe["slot"] == str(slot), "incorrect_gpu_environment")
        _check(probe["conda"] == env["CONDA_PREFIX"]
               and Path(probe["python"]).resolve() == Path(sys.executable).resolve(), "incorrect_conda_python")


def _report(name: str, operation, *args) -> bool:
    try:
        operation(*args)
    except Exception as exc:
        failure = api_failure(exc)
        if isinstance(exc, SmokeFailure):
            failure["category"] = exc.category
        print(json.dumps({"check": name, "ok": False, **failure}), flush=True)
        return False
    print(json.dumps({"check": name, "ok": True}), flush=True)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="显式允许调用真实 API")
    parser.add_argument("--model-id", default="deepseek-flash", choices=["deepseek-flash", "deepseek-v4-pro"])
    parser.add_argument("--base-url")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--cuda-devices", default="0,1")
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("必须显式传入 --live 才会调用真实 API")
    gpus = args.cuda_devices.split(",")
    if args.timeout <= 0 or len(gpus) != 2 or len(set(gpus)) != 2 or not all(gpu.isdecimal() for gpu in gpus):
        parser.error("需提供正的超时时间和两个不同的 CUDA 设备编号")
    checks = []

    def orchestrator(check):
        model = _build_model("deepseek", args.model_id, None, args.base_url,
                             timeout=args.timeout, max_retries=0)
        check(model)

    checks.append(_report("orchestrator_single", orchestrator, check_single))
    checks.append(_report("orchestrator_multi_turn_tools", orchestrator, check_tools))
    checks.append(_report("claude_non_interactive_json", lambda: check_claude_json(_claude_env(), args.timeout)))

    def parallel_edits():
        env = _claude_env()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_report, f"claude_slot_{slot}_edit_execute_env",
                                   check_claude_edit, env, args.timeout, slot, gpu)
                       for slot, gpu in enumerate(gpus)]
            results = [future.result() for future in futures]
        _check(all(results), "parallel_claude_check_failed")

    checks.append(_report("claude_same_account_concurrency", parallel_edits))
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
