"""Getting the image where it has to be: for real, or as a plan that changes nothing."""

import boto3
import pytest

from easy_sm.aws import Aws
from easy_sm.docker import Docker
from easy_sm.errors import DockerError, ImageError
from easy_sm.project import Project
from easy_sm.publishing import (
    DryRunPublisher,
    EcrPublisher,
    EcrRegistry,
    ImagePublisher,
)


@pytest.fixture
def project(tmp_path, monkeypatch) -> Project:
    """A new project on a machine with neither docker nor uv."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    Project.create(tmp_path / "churn")
    return Project.open(tmp_path / "churn" / "easy_sm.toml")


def test_ecr_uri():
    registry = EcrRegistry(Aws(boto3.Session(region_name="eu-west-1"), account="123"))
    assert registry.uri("churn:abc") == "123.dkr.ecr.eu-west-1.amazonaws.com/churn:abc"


def test_a_dry_run_works_where_a_real_build_cannot(project):
    (project.root / "uv.lock").write_text("version = 1\n")
    image = DryRunPublisher(project, Docker()).build()
    assert image.tag.startswith("churn:")
    assert image.plan == {"tag": image.tag, "build": None}  # None: no Docker here to ask
    with pytest.raises(DockerError):
        EcrPublisher(project, Docker()).build()


def test_a_dry_run_never_writes_the_lock_file(project):
    with pytest.raises(ImageError, match="--dry-run never runs uv lock"):
        DryRunPublisher(project, Docker()).build()
    assert not (project.root / "uv.lock").exists()


def test_the_dry_run_option_chooses_the_publisher(project):
    assert isinstance(ImagePublisher.choose(True, project, Docker()), DryRunPublisher)
    assert isinstance(ImagePublisher.choose(False, project, Docker()), EcrPublisher)
