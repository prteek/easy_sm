"""An easy_sm project: a folder with easy_sm.toml, src/ and data/, and the git repo around it."""

import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar

from easy_sm.config import Config
from easy_sm.errors import ConfigError, ImageError, InvalidValue


@dataclass(frozen=True)
class GitRepo:
    folder: Path

    def commit(self, paths: Sequence[str]) -> str | None:
        """HEAD's sha, with '-dirty' if one of paths is changed or untracked; None outside a git
        repo (or without git). Other files, such as logs or notes, don't count."""
        try:
            sha = self._git("rev-parse", "HEAD")
            dirty = self._git("status", "--porcelain", "--", *paths)
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        return f"{sha}-dirty" if dirty else sha

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.folder, capture_output=True, text=True, check=True
        ).stdout.strip()


@dataclass(frozen=True)
class Project:
    root: Path
    config: Config

    # What a training job depends on besides the config, which sets its env and size.
    TRAINING_FILES: ClassVar[tuple[str, ...]] = ("src", "pyproject.toml", "uv.lock", "Dockerfile")
    LOCAL_DIR: ClassVar[str] = ".easy_sm"  # models and outputs of local runs
    NAME_PLACEHOLDER: ClassVar[str] = "__APP_NAME__"

    # --- opening and creating ---

    @classmethod
    def open(cls, config_path: Path) -> "Project":
        """The project a config file belongs to: the folder the file is in."""
        return cls(config_path.parent, Config.load(config_path))

    @classmethod
    def create(cls, folder: Path, name: str | None = None) -> list[Path]:
        """Write the scaffold into folder and return the files created.

        Never overwrites: if any file already exists, nothing is written.
        """
        name = name or cls.app_name_from_folder(folder)
        Config.check_app_name(name)

        targets = {folder / rel: text.replace(cls.NAME_PLACEHOLDER, name) for rel, text in cls._scaffold().items()}
        existing = [str(path) for path in targets if path.exists()]
        if existing:
            raise ConfigError("Not overwriting existing files: " + ", ".join(sorted(existing)))

        for path, text in targets.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return sorted(targets)

    @staticmethod
    def app_name_from_folder(folder: Path) -> str:
        """'My Churn_Model' → 'my-churn-model'."""
        return re.sub(r"[^a-z0-9]+", "-", folder.resolve().name.lower()).strip("-")

    @classmethod
    def _scaffold(cls) -> dict[str, str]:
        """Relative path → file contents (still containing the placeholder)."""
        return cls._read_tree(files("easy_sm") / "scaffold")

    @classmethod
    def _read_tree(cls, node: Traversable, prefix: str = "") -> dict[str, str]:
        result: dict[str, str] = {}
        for child in node.iterdir():
            if child.name == "__pycache__":
                continue
            if child.is_dir():
                result.update(cls._read_tree(child, f"{prefix}{child.name}/"))
            else:
                result[f"{prefix}{child.name}"] = child.read_text()
        return result

    def for_model(self, name: str | None) -> "Project":
        """This project with [models.NAME] folded into its [train] settings; unchanged without a name."""
        return self if name is None else replace(self, config=self.config.for_model(name))

    # --- where things are (asking creates nothing) ---

    @property
    def src_dir(self) -> Path:
        return self.root / "src"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def output_dir(self) -> Path:
        return self._local_dir / "output"

    def model_dir(self, model: str | None = None) -> Path:
        """Where local runs keep the trained model. Each named model has its own folder, so
        training one doesn't erase another."""
        return self._local_dir / "models" / model if model else self._local_dir / "model"

    def folder(self, path: str | Path) -> Path:
        """A folder given by the user: relative ones start at the project, not the current folder."""
        return self.root / path  # pathlib keeps an absolute path as it is

    @property
    def _local_dir(self) -> Path:
        return (self.root / self.LOCAL_DIR).resolve()

    # --- dependencies ---

    @property
    def python_version(self) -> str:
        """'3.13' from .python-version, else the first version in requires-python ('>=3.13')."""
        pinned, pyproject = self.root / ".python-version", self.root / "pyproject.toml"
        if pinned.is_file():
            return pinned.read_text().strip()
        if not pyproject.is_file():
            raise ImageError(f"{pyproject} not found")
        match = re.search(r'requires-python\s*=\s*"[^"\d]*(\d+\.\d+)', pyproject.read_text())
        if not match:
            raise ImageError("Set requires-python in pyproject.toml (e.g. \">=3.13\") or add .python-version")
        return match.group(1)

    def lock(self) -> None:
        """Write uv.lock if there is none yet."""
        if (self.root / "uv.lock").is_file():
            return
        try:
            subprocess.run(["uv", "lock"], cwd=self.root, stdout=sys.stderr, check=True)
        except FileNotFoundError as e:
            raise ImageError("'uv' is not installed or not on PATH") from e
        except subprocess.CalledProcessError as e:
            raise ImageError(f"'uv lock ...' failed with exit code {e.returncode}") from e

    # --- local runs ---

    def make_local_dirs(self, model: str | None = None) -> None:
        self.model_dir(model).mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self._local_dir / ".gitignore").write_text("*\n")  # like .pytest_cache: the folder ignores itself

    def empty_model_dir(self, model: str | None = None) -> None:
        """SageMaker starts every training job with an empty model folder; do the same."""
        shutil.rmtree(self.model_dir(model))
        self.model_dir(model).mkdir()

    def check_script(self, command: list[str]) -> None:
        """Catch a mistyped script name before starting a container (or, later, a cloud machine)."""
        if command and command[0].endswith(".py") and not (self.src_dir / command[0]).is_file():
            raise InvalidValue(f"{self.src_dir / command[0]} not found")

    # --- lineage ---

    def git_commit(self) -> str | None:
        """The commit a training job runs, recorded on the job so a model can be traced to its code."""
        return GitRepo(self.root).commit([*self.TRAINING_FILES, self.config.path.name])
