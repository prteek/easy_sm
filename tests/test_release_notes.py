"""Release notes come from CHANGELOG.md; CI fails if the current version has no section."""

import importlib.util
from pathlib import Path

from easy_sm import __version__

SCRIPT = Path(__file__).parent.parent / "scripts" / "release_notes.py"
spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
assert spec and spec.loader
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)

CHANGELOG = """# Changelog

## 2.1.0 - 2026-12-02

### Added

- New thing

## 2.0.10 - 2026-11-05

- Ten

## 2.0.1 - 2026-11-04

- One
"""


def test_section_is_the_text_up_to_the_next_version():
    assert release_notes.section(CHANGELOG, "2.1.0") == "### Added\n\n- New thing"


def test_version_must_match_exactly_not_as_a_prefix():
    assert release_notes.section(CHANGELOG, "2.0.1") == "- One"
    assert release_notes.section(CHANGELOG, "2.0") is None


def test_missing_version_has_no_section():
    assert release_notes.section(CHANGELOG, "9.9.9") is None


def test_tag_name_with_v_prints_the_notes(capsys):
    assert release_notes.main([f"v{__version__}"]) == 0
    assert capsys.readouterr().out.strip()


def test_missing_version_exits_1_with_a_hint(capsys):
    assert release_notes.main(["9.9.9"]) == 1
    assert "add one before releasing" in capsys.readouterr().err


def test_current_version_has_release_notes_in_the_changelog():
    # Bumping easy_sm/__init__.py without a CHANGELOG.md section fails CI, so a tag can't be pushed
    # (tags come only after CI is green) and PyPI never gets a version without notes.
    assert release_notes.section(release_notes.CHANGELOG.read_text(), __version__), (
        f"add '## {__version__} - YYYY-MM-DD' to CHANGELOG.md"
    )
