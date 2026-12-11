"""API 日志分类与凭据脱敏。"""

import re
import subprocess
from collections.abc import Mapping


def redact_credentials(text: str, env: Mapping[str, str]) -> str:
    # 先替换较长的值，避免两个凭据有共同前缀时留下后缀。
    secret_names = {"ANTHROPIC_AUTH_TOKEN", "LANGSMITH_API_KEY", "ARK_API_KEY"}
    secrets = {
        value for name, value in env.items() if value
        and (name in secret_names or name.endswith("_API_KEY"))
    }
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)(Bearer\s+)[\w.+/~=-]+", r"\1[REDACTED]", text)


def api_failure(exc: Exception) -> dict:
    """从 SDK 异常中提取可记录的字段，不输出请求头或异常正文。"""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = None
    if status in (401, 403) or name in {"AuthenticationError", "PermissionDeniedError"}:
        category = "authentication"
    elif status == 429 or name == "RateLimitError":
        category = "rate_limit"
    elif isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) or name == "APITimeoutError" or status in (408, 504):
        category = "timeout"
    elif isinstance(exc, ConnectionError) or name == "APIConnectionError":
        category = "network"
    else:
        category = "error"
    return {"category": category, "status_code": status, "exception_type": name}


def claude_api_failure(stdout: str, stderr: str) -> str | None:
    """Claude CLI 有时只在 stdout 的 JSON 中返回 API 错误。"""
    message = f"{stderr}\n{stdout}".lower()
    if re.search(r"\b(401|403|authentication_error|permission_error|unauthorized|invalid api key)\b", message):
        return "authentication"
    if re.search(r"\b(429|rate_limit_error|rate limit(?:ed)?|too many requests)\b", message):
        return "rate_limit"
    if re.search(r"\b(408|504|etimedout|timed?\s*out|timeout)\b", message):
        return "timeout"
    if re.search(r"\b(econnreset|econnrefused|enotfound|eai_again|unable to connect|connection error)\b", message):
        return "network"
    return None
