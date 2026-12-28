"""The docker program. This is the only place that starts it."""

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from easy_sm.errors import DockerError


class Docker:
    """docker's own output goes to stderr, so stdout stays clean for the command's result."""

    # SageMaker runs x86 machines; on an ARM Mac Docker emulates this (slower, but it works).
    PLATFORM: ClassVar[str] = "linux/amd64"

    def has_image(self, tag: str) -> bool:
        return self._start(["docker", "image", "inspect", tag], capture_output=True).returncode == 0

    def build_command(self, context: Path, tag: str) -> list[str]:
        return ["docker", "buildx", "build", "--platform", self.PLATFORM, "--load", "-t", tag, str(context)]

    def build(self, context: Path, tag: str) -> None:
        code = self._start(self.build_command(context, tag), stdout=sys.stderr).returncode
        if code != 0:
            raise DockerError(f"'docker buildx build ...' failed with exit code {code}")

    def run(self, command: Sequence[str], secrets: Mapping[str, str]) -> int:
        """Run a container; return its exit code. secrets are added to docker's environment only,
        for the `-e NAME` arguments of the command to pick up."""
        return self._start(command, stdout=sys.stderr, env={**os.environ, **secrets}).returncode

    def push(self, tag: str, uri: str, user: str, password: str) -> None:
        """Push a local image to the registry in uri."""
        registry = uri.split("/")[0]
        self._registry_step(["docker", "login", "--username", user, "--password-stdin", registry], password)
        self._registry_step(["docker", "tag", tag, uri])
        self._registry_step(["docker", "push", uri])

    def _registry_step(self, command: Sequence[str], stdin: str | None = None) -> None:
        code = self._start(command, input=stdin, text=True, stdout=sys.stderr).returncode
        if code != 0:
            raise DockerError(f"'{' '.join(command[:2])}' failed with exit code {code}")

    @staticmethod
    def _start(command: Sequence[str], **options: Any) -> "subprocess.CompletedProcess[Any]":
        try:
            return subprocess.run(command, check=False, **options)
        except FileNotFoundError as e:
            raise DockerError("'docker' is not installed or not on PATH") from e
