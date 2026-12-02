"""Print the CHANGELOG.md section for one version, for the GitHub release (publish.yml).

    python scripts/release_notes.py 2.1.0 > notes.md

Exits 1 with a message on stderr if CHANGELOG.md has no section for that version.
Standard library only, so CI can run it without installing anything.
"""

import sys
from pathlib import Path

CHANGELOG = Path(__file__).parent.parent / "CHANGELOG.md"


def section(text: str, version: str) -> str | None:
    """The body under '## <version>' (up to the next '## ' heading), or None if there is none."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        heading = line.removeprefix("## ")
        if heading != line and heading.split(" ")[0] == version:
            body = []
            for next_line in lines[i + 1 :]:
                if next_line.startswith("## "):
                    break
                body.append(next_line)
            return "\n".join(body).strip() or None
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: release_notes.py VERSION (e.g. 2.1.0 or v2.1.0)", file=sys.stderr)
        return 2
    version = argv[0].removeprefix("v")
    notes = section(CHANGELOG.read_text(), version)
    if notes is None:
        print(f"CHANGELOG.md has no section '## {version}'; add one before releasing", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
