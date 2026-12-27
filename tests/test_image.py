"""What goes into the image, and when its tag changes. No Docker needed."""

from pathlib import Path

import pytest

from easy_sm.docker import Docker
from easy_sm.errors import DockerError, ImageError
from easy_sm.image import Image
from easy_sm.project import Project


@pytest.fixture
def project(tmp_path: Path) -> Path:
    Project.create(tmp_path, name="churn")
    (tmp_path / "uv.lock").write_text("version = 1\n")  # stands in for `uv lock` output
    return tmp_path


def image_of(project: Path) -> Image:
    return Image.of(Project.open(project / "easy_sm.toml"))


def tag_of(project: Path) -> str:
    return image_of(project).hash


# --- when the tag changes ---


def test_same_files_give_the_same_tag(project):
    assert tag_of(project) == tag_of(project)
    assert len(tag_of(project)) == 12


def test_editing_training_code_changes_the_tag(project):
    before = tag_of(project)
    (project / "src" / "train.py").write_text("def train(input_dir, model_dir): pass\n")
    assert tag_of(project) != before


def test_adding_a_dependency_changes_the_tag(project):
    before = tag_of(project)
    (project / "uv.lock").write_text("version = 1\n[[package]]\nname = 'pandas'\n")
    assert tag_of(project) != before


def test_readme_data_and_config_do_not_change_the_tag(project):
    before = tag_of(project)
    (project / "README.md").write_text("notes")
    (project / "data" / "train.csv").write_text("feature,target\n9,9\n")
    (project / "easy_sm.toml").write_text('app_name = "other"\n')
    assert tag_of(project) == before


def test_caches_and_hidden_files_are_left_out(project):
    before = tag_of(project)
    (project / "src" / "__pycache__").mkdir()
    (project / "src" / "__pycache__" / "train.cpython-313.pyc").write_bytes(b"\x00")
    (project / "src" / ".DS_Store").write_bytes(b"\x00")
    (project / "src" / ".env").write_text("SECRET=1")
    assert tag_of(project) == before


def test_renaming_a_file_changes_the_tag(project):
    before = tag_of(project)
    (project / "src" / "predict.py").rename(project / "src" / "serve.py")
    assert tag_of(project) != before


# --- what goes into the build folder ---


def test_build_folder_has_code_runtime_dependencies_and_dockerfile(project):
    names = set(image_of(project).files)
    assert {"pyproject.toml", "uv.lock", "Dockerfile", "src/train.py", "src/predict.py"} <= names
    assert "runtime/__main__.py" in names
    assert not any(name.startswith("data/") for name in names)


def test_build_folder_matches_the_files(project, tmp_path):
    image = image_of(project)
    dest = tmp_path / "context"
    image.write_to(dest)
    assert (dest / "src" / "train.py").read_bytes() == image.files["src/train.py"]


def test_own_dockerfile_replaces_the_generated_one(project):
    before = tag_of(project)
    (project / "Dockerfile").write_text("FROM python:3.13\n")
    assert image_of(project).files["Dockerfile"] == b"FROM python:3.13\n"
    assert tag_of(project) != before


def test_missing_lock_file_is_an_error(project):
    (project / "uv.lock").unlink()
    with pytest.raises(ImageError, match="uv lock"):
        image_of(project)


# --- Dockerfile and build command ---


def test_python_version_comes_from_requires_python(project):
    assert Project.open(project / "easy_sm.toml").python_version == "3.13"


def test_python_version_file_wins(project):
    (project / ".python-version").write_text("3.12\n")
    assert Project.open(project / "easy_sm.toml").python_version == "3.12"


def test_dockerfile_installs_dependencies_before_copying_code():
    text = Image.dockerfile("3.13")
    assert text.startswith("FROM python:3.13-slim")
    assert text.index("uv sync") < text.index("COPY src/")
    assert 'ENTRYPOINT ["python", "-m", "runtime"]' in text


def test_build_command_targets_sagemakers_x86_machines():
    command = Docker().build_command(Path("/tmp/ctx"), "churn:abc123")
    assert command[:3] == ["docker", "buildx", "build"]
    assert "linux/amd64" in command
    assert command[-3:] == ["-t", "churn:abc123", "/tmp/ctx"]


# --- without Docker ---


@pytest.fixture
def no_docker(tmp_path, monkeypatch):
    """A PATH with no programs on it, like a machine without Docker."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))


def test_the_tag_needs_no_docker(project, no_docker):
    assert image_of(project).tag == f"churn:{tag_of(project)}"


def test_missing_docker_is_an_error_that_says_so(no_docker):
    with pytest.raises(DockerError, match="'docker' is not installed or not on PATH"):
        Docker().has_image("churn:abc")


def test_whether_an_image_exists_is_unknown_without_docker(project, no_docker):
    assert image_of(project).exists(Docker()) is None


def test_the_image_keeps_the_files_it_was_read_from(project):
    """The tag and the build use the same bytes, even if a file is edited in between."""
    image = image_of(project)
    before = image.tag
    (project / "src" / "train.py").write_text("changed\n")
    assert image.tag == before
    assert image_of(project).tag != before
