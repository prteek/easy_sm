"""Small helpers of `run` and `endpoints invoke`. Moves to the job and endpoint classes."""

import urllib.error
import urllib.request
from pathlib import Path

from easy_sm.errors import EasySmError, InvalidValue


def parse_env(pairs: list[str]) -> dict[str, str]:
    """['A=1', 'B=x=y'] → {'A': '1', 'B': 'x=y'}. Values may contain '=' or be empty."""
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise InvalidValue(f"--env '{pair}' must look like KEY=VALUE")
        env[key] = value
    return env


def request_body(data: str) -> bytes:
    """'-d {...}' is sent as is; '-d @file.json' sends the file's contents."""
    if data.startswith("@"):
        try:
            return Path(data[1:]).read_bytes()
        except OSError as e:
            raise InvalidValue(str(e)) from e
    return data.encode()


def invoke(port: int, body: bytes, content_type: str) -> tuple[int, bytes]:
    """POST to a local endpoint. Return (HTTP status, response body)."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/invocations",
        data=body,
        headers={"Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except urllib.error.URLError as e:
        raise EasySmError(
            f"Nothing answering on port {port}. Start it with 'easy_sm endpoints serve --local'."
        ) from e
