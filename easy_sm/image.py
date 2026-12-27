"""The project's Docker image, tagged with a hash of everything that goes into it.

The same files feed both the hash and the build, so the tag changes exactly when the
image would: edit src/ or the dependencies and the tag changes; edit a README and it doesn't.
"""

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from easy_sm.docker import Docker
from easy_sm.errors import DockerError, ImageError
from easy_sm.project import Project


@dataclass(frozen=True)
class Image:
    """The files are read once, by Image.of(), so the tag and the build always describe the same bytes."""

    app_name: str
    files: dict[str, bytes]  # path in the build folder → contents

    RUNTIME_DIR: ClassVar[Path] = Path(__file__).parent / "runtime"
    UV_VERSION: ClassVar[str] = "0.11.1"
    GUNICORN_VERSION: ClassVar[str] = "23.0.0"

    # --- what goes in ---

    @classmethod
    def of(cls, project: Project) -> "Image":
        """The image the project's files would give now. Needs uv.lock, but not Docker."""
        root = project.root
        if not (root / "uv.lock").is_file():
            raise ImageError(f"{root / 'uv.lock'} not found. Run 'uv lock' or 'easy_sm build'.")
        custom = root / "Dockerfile"
        files = {
            "pyproject.toml": (root / "pyproject.toml").read_bytes(),
            "uv.lock": (root / "uv.lock").read_bytes(),
            **cls._read_folder(project.src_dir, "src"),
            **cls._read_folder(cls.RUNTIME_DIR, "runtime"),
            "Dockerfile": (
                custom.read_bytes() if custom.is_file() else cls.dockerfile(project.python_version).encode()
            ),
        }
        return cls(project.config.get("app_name"), files)

    @classmethod
    def dockerfile(cls, python: str) -> str:
        """The Dockerfile used when the project has none of its own."""
        return f"""\
FROM python:{python}-slim
COPY --from=ghcr.io/astral-sh/uv:{cls.UV_VERSION} /uv /bin/uv
ENV PATH=/opt/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /opt/app
# Dependencies first: a change to src/ alone doesn't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project \\
 && uv pip install --python /opt/app/.venv/bin/python gunicorn=={cls.GUNICORN_VERSION}
COPY runtime/ runtime/
COPY src/ src/
ENTRYPOINT ["python", "-m", "runtime"]
"""

    @staticmethod
    def _read_folder(folder: Path, prefix: str) -> dict[str, bytes]:
        """Files under folder, skipping caches and hidden files (.DS_Store, .env)."""
        if not folder.is_dir():
            raise ImageError(f"{folder} not found")
        return {
            f"{prefix}/{path.relative_to(folder).as_posix()}": path.read_bytes()
            for path in folder.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
            and not any(part.startswith(".") for part in path.relative_to(folder).parts)
        }

    # --- its name ---

    @property
    def hash(self) -> str:
        """12 hex characters that change whenever any file name or content changes."""
        digest = hashlib.sha256()
        for name in sorted(self.files):
            digest.update(name.encode() + b"\0" + self.files[name] + b"\0")
        return digest.hexdigest()[:12]

    @property
    def tag(self) -> str:
        return f"{self.app_name}:{self.hash}"

    # --- building ---

    def exists(self, docker: Docker) -> bool | None:
        """True if Docker already has this image; None if Docker isn't available to ask."""
        try:
            return docker.has_image(self.tag)
        except DockerError:
            return None

    def build(self, docker: Docker) -> None:
        """Build the image unless one with this tag already exists."""
        if docker.has_image(self.tag):
            return
        with tempfile.TemporaryDirectory() as tmp:
            self.write_to(Path(tmp))
            docker.build(Path(tmp), self.tag)

    def write_to(self, dest: Path) -> None:
        for name, content in self.files.items():
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
