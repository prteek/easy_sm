"""Containers of the project's image on this machine, laid out the way SageMaker lays them out."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from easy_sm.docker import Docker


@dataclass(frozen=True, kw_only=True)
class Container(ABC):
    """command() puts the `docker run` arguments together; each kind of container adds only its own
    ports, folders and arguments."""

    tag: str
    env: Mapping[str, str] = field(default_factory=dict)
    # AWS credentials. Only their names go in the command: `-e NAME` makes docker copy the value from
    # its own environment, so secrets never show in the process list, --dry-run or this object's repr.
    credentials: Mapping[str, str] = field(default_factory=dict, repr=False)

    def command(self) -> list[str]:
        command = ["docker", "run", "--rm", "--platform", Docker.PLATFORM]
        for name in self.credentials:
            command += ["-e", name]
        command += self._ports()
        for folder, target in self._mounts():
            command += ["-v", f"{folder.resolve()}:{target}"]
        for name, value in self.env.items():
            command += ["-e", f"{name}={value}"]  # one argument each, so a value can't become a docker flag
        return [*command, self.tag, *self._arguments()]

    def run(self, docker: Docker) -> int:
        """Run it to the end; return its exit code."""
        return docker.run(self.command(), self.credentials)

    def _ports(self) -> list[str]:
        return []

    @abstractmethod
    def _mounts(self) -> list[tuple[Path, str]]:
        """(folder here, where the container sees it)."""

    @abstractmethod
    def _arguments(self) -> list[str]:
        """What the image is asked to do."""


@dataclass(frozen=True, kw_only=True)
class TrainContainer(Container):
    data_dir: Path
    model_dir: Path
    output_dir: Path

    def _mounts(self) -> list[tuple[Path, str]]:
        return [
            (self.data_dir, "/opt/ml/input/data/training:ro"),
            (self.model_dir, "/opt/ml/model"),
            (self.output_dir, "/opt/ml/output"),
        ]

    def _arguments(self) -> list[str]:
        return ["train"]


@dataclass(frozen=True, kw_only=True)
class RunContainer(Container):
    data_dir: Path
    output_dir: Path
    program: Sequence[str]

    def _mounts(self) -> list[tuple[Path, str]]:
        return [
            (self.data_dir, "/opt/ml/processing/input:ro"),
            (self.output_dir, "/opt/ml/processing/output"),
        ]

    def _arguments(self) -> list[str]:
        return ["run", *self.program]


@dataclass(frozen=True, kw_only=True)
class ServeContainer(Container):
    model_dir: Path
    port: int

    def _ports(self) -> list[str]:
        return ["-p", f"127.0.0.1:{self.port}:8080"]  # reachable from this machine only

    def _mounts(self) -> list[tuple[Path, str]]:
        return [(self.model_dir, "/opt/ml/model:ro")]

    def _arguments(self) -> list[str]:
        return ["serve"]
