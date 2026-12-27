"""Run the project's image with local Docker, laid out the way SageMaker lays it out.

The *_command functions only build the `docker run` argument list; docker() runs one.
"""

import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from easy_sm.errors import ImageError, InvalidValue
from easy_sm.image import PLATFORM

LOCAL_DIR = ".easy_sm"  # model and outputs of local runs, inside the project


def local_paths(project_dir: Path, model: str | None = None) -> tuple[Path, Path]:
    """(model dir, output dir) inside .easy_sm/, without creating anything. With a model name the
    model dir is .easy_sm/models/NAME, so training one model doesn't erase another."""
    base = (project_dir / LOCAL_DIR).resolve()
    return (base / "models" / model if model else base / "model"), base / "output"


def local_dirs(project_dir: Path, model: str | None = None) -> tuple[Path, Path]:
    """Create .easy_sm/ (ignored by git) and return (model dir, output dir)."""
    model_dir, output_dir = local_paths(project_dir, model)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / LOCAL_DIR / ".gitignore").write_text("*\n")  # like .pytest_cache: the folder ignores itself
    return model_dir, output_dir


def empty(folder: Path) -> None:
    """SageMaker starts every training job with an empty model folder; do the same."""
    shutil.rmtree(folder)
    folder.mkdir()


def docker_run(passed: Sequence[str] = ()) -> list[str]:
    """`-e NAME` without a value makes docker copy NAME from its own environment, so secrets
    (AWS credentials) never appear in the command line, the process list or --dry-run output."""
    args = ["docker", "run", "--rm", "--platform", PLATFORM]
    for name in passed:
        args += ["-e", name]
    return args


def env_args(env: dict[str, str]) -> list[str]:
    """{"A": "1"} → ["-e", "A=1"]: one argument each, so a value can't become a docker flag."""
    args: list[str] = []
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return args


def train_command(
    tag: str, data_dir: Path, model_dir: Path, output_dir: Path, passed: Sequence[str] = (),
    env: dict[str, str] | None = None,
) -> list[str]:
    return [
        *docker_run(passed),
        "-v", f"{data_dir.resolve()}:/opt/ml/input/data/training:ro",
        "-v", f"{model_dir.resolve()}:/opt/ml/model",
        "-v", f"{output_dir.resolve()}:/opt/ml/output",
        *env_args(env or {}),
        tag, "train",
    ]  # fmt: skip


def run_command(
    tag: str, data_dir: Path, output_dir: Path, env: dict[str, str], command: list[str], passed: Sequence[str] = ()
) -> list[str]:
    return [
        *docker_run(passed),
        "-v", f"{data_dir.resolve()}:/opt/ml/processing/input:ro",
        "-v", f"{output_dir.resolve()}:/opt/ml/processing/output",
        *env_args(env),
        tag, "run", *command,
    ]  # fmt: skip


def serve_command(
    tag: str, model_dir: Path, port: int, passed: Sequence[str] = (), env: dict[str, str] | None = None
) -> list[str]:
    return [
        *docker_run(passed),
        "-p", f"127.0.0.1:{port}:8080",  # reachable from this machine only
        "-v", f"{model_dir.resolve()}:/opt/ml/model:ro",
        *env_args(env or {}),
        tag, "serve",
    ]  # fmt: skip


def parse_env(pairs: list[str]) -> dict[str, str]:
    """['A=1', 'B=x=y'] → {'A': '1', 'B': 'x=y'}. Values may contain '=' or be empty."""
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise InvalidValue(f"--env '{pair}' must look like KEY=VALUE")
        env[key] = value
    return env


def check_script(src_dir: Path, command: list[str]) -> None:
    """Catch a mistyped script name before starting a container (or, later, a cloud machine)."""
    if command and command[0].endswith(".py") and not (src_dir / command[0]).is_file():
        raise InvalidValue(f"{src_dir / command[0]} not found")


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
        raise ImageError(
            f"Nothing answering on port {port}. Start it with 'easy_sm endpoints serve --local'."
        ) from e


def docker(command: list[str], secrets: dict[str, str] | None = None) -> int:
    """Run docker with its output on stderr; return the container's exit code. secrets are added
    to docker's environment only, for the `-e NAME` arguments to pick up."""
    env = {**os.environ, **secrets} if secrets else None
    try:
        return subprocess.run(command, stdout=sys.stderr, env=env, check=False).returncode
    except FileNotFoundError as e:
        raise ImageError("'docker' is not installed or not on PATH") from e
