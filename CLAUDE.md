# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**easy_sm** is a Python CLI (Python >=3.13, built on Typer) for prototyping SageMaker training, jobs and endpoints locally with Docker, then running the same commands in the cloud.

**Version 2 (2.0.0) is a complete rewrite** with no backward compatibility with 1.x; 1.x lives only in git history and on PyPI. Released 2026-11-04. The design and its reasons are in `telemetry.txt` (DECISION entries, 2026-11-03 onward). Only describe and document what exists in the code now.

### Design principles
- **hf-style CLI**: commands grouped by resource then action (`easy_sm jobs ls`), the main object as a positional argument, sensible defaults, `--local` to run the same command in local Docker
- **Settings lookup**: flag → environment variable → `easy_sm.toml` → built-in default
- **Pipe-friendly**: stdout carries only data (names, paths, tables); messages, logs and errors go to stderr
- **Minimal**: runtime dependencies are only `typer` and `boto3`; no SageMaker SDK, no Docker SDK

## Commands

```bash
uv venv -p 3.13 && uv pip install -e . --group dev   # dev setup
.venv/bin/pytest                                      # tests
.venv/bin/mypy easy_sm/                               # type check
.venv/bin/ruff check easy_sm/ tests/                  # lint
.venv/bin/easy_sm --help
```

## What exists (3.1.1)

```
easy_sm/
├── __init__.py        # __version__ (single source; pyproject reads it)
├── __main__.py        # assembles the Typer app from commands/ (in --help order); --config; exports app and cli
├── commands/          # Typer functions: parse options, call the library, print
│   ├── options.py     # options shared by several commands (--local, --model, --dry-run, --format, ...)
│   ├── project.py     # init, env, build, push, dockerfile, skill
│   ├── train.py       # train, run (cloud or --local); launch(): start any JobSpec and follow it
│   ├── endpoints.py   # endpoints serve/deploy/invoke/traffic/rollback/ls/describe/delete (delete never uses a default name)
│   ├── jobs.py        # jobs ls/inspect/logs/cancel/artifacts
│   └── data.py        # data upload
├── handler.py         # Run (ctx.obj: config path, output, docker), ErrorHandlingGroup: errors → message + exit code
├── errors.py          # EasySmError(exit_code) and its subclasses
├── output.py          # Output → TableOutput, JsonOutput (--format, and errors in that format)
├── config.py          # Config: easy_sm.toml loading/validation, SETTINGS table, resolve(), for_model() (folds [models.NAME] into [train]
│                      #   + EASY_SM_MODEL); ModelSpec and VariantSpec check their own tables
├── project.py         # Project: create() (init; never overwrites), folders, .easy_sm/ (--model: .easy_sm/models/NAME), uv lock;
│                      #   GitRepo: commit sha, -dirty for changes in TRAINING_FILES or the config
├── image.py           # Image.of(project): files → hash, tag, build folder; generated uv Dockerfile
├── docker.py          # Docker: the only place that runs docker
├── containers.py      # Container → Train/Run/ServeContainer: docker run argv (AWS credentials as `-e NAME` only)
├── aws.py             # Aws (session from the default credential chain, account, clients, container credentials),
│                      #   S3Path (checks, default bucket, upload), ResourceName (names, belongs_to)
├── publishing.py      # ImagePublisher → EcrPublisher, DryRunPublisher; EcrRegistry (ECR lookup and push); ReadyImage
├── jobs.py            # Job → TrainingJob, ProcessingJob (status, logs, follow, stop); JobRepository (find, recent, latest_trained);
│                      #   JobSpec → TrainingSpec, ProcessingSpec (Create*Job requests); JobLauncher (prepare, start)
├── deployment.py      # ModelSource → LatestJob, LatestModelJob, NamedJob, Tarball; Hosting → InstanceHosting, ServerlessHosting;
│                      #   Deployment → SingleModelDeployment, VariantsDeployment (requests); DeploymentPlanner
├── endpoints.py       # PredictionTarget → Endpoint (deploy, wait, traffic, rollback, details, delete), LocalEndpoint; EndpointDetails
├── skill.md           # agent guide written by `easy_sm skill`; tests/test_agents.py fails if a command is missing from it
├── runtime/           # runs INSIDE the image as top-level `runtime`: stdlib only, relative imports
│   ├── __init__.py    # /opt/ml paths, load_from() to import user code from src/
│   ├── __main__.py    # python -m runtime train | serve | run COMMAND...
│   ├── train.py       # run_training(): calls train(), failure file for SageMaker
│   ├── serve.py       # make_app(handler): WSGI app (/ping, /invocations); gunicorn via create(), worker_count();
│   │                  #   Handler may raise with a 4xx status_code, set content_type for non-JSON results,
│   │                  #   or set accepts to limit request types (checked at startup)
│   └── run.py         # build_command() (.py → python), exec in src/
└── scaffold/          # files `easy_sm init` writes into a new project
    ├── easy_sm.toml
    ├── pyproject.toml
    ├── src/train.py   # user contract: train(input_dir, model_dir)
    ├── src/predict.py # user contract: Handler(model_dir), __call__(data)
    └── data/train.csv # un-ignored in .gitignore (repo ignores *.csv)
tests/                 # plain pytest, no mocks
diagrams/              # .excalidraw flow diagrams + README tables; generated by diagrams/make_diagrams.py (needs Graphviz)
scripts/build_pages.py # renders .github/README.md for the Pages site (pages.yml)
scripts/release_notes.py # prints CHANGELOG.md's section for a version (publish.yml); tests/test_release_notes.py
CHANGELOG.md           # release notes, newest first: '## X.Y.Z - YYYY-MM-DD' per version
pyproject.toml         # packaging (hatchling), dev dependency group, pytest/mypy config
```

### Documentation files
- `.github/README.md`: user guide, PyPI page and (via `pages.yml`) the GitHub Pages site. Minimal: two example workflows (train/deploy, run a script), command table, hf credits
- `easy_sm/skill.md`: guide for coding agents, written by `easy_sm skill`. A test fails if a command is missing from it
- `diagrams/`: flows and call maps. When a command or check changes, update `make_diagrams.py` and run `python3 diagrams/make_diagrams.py diagrams`
- `overview.txt`, `telemetry.txt`, `todolist.txt`: project docs (see `/dev:project-docs` under Skills)
- When adding a command: update `skill.md`, the README command table and the diagrams
- `easy_sm dockerfile` prints a header of rules plus `Image.dockerfile(...)`; users save it with `> Dockerfile` (no `--write`: piping does it). A project `Dockerfile` replaces the generated one in `Image.of()`

### Design rule: every concept is one class
- No module-level functions in the library: behaviour lives on the class it belongs to. `tests/test_structure.py` fails otherwise, and if the library imports from `commands/`
- Collaborators (`Aws`, `Docker`, `ImagePublisher`) are passed in through constructors or arguments. No globals, no singletons
- Data is a frozen dataclass; dicts are only boto3 requests and responses
- A choice between kinds is a subclass, not an `if`: `Job`, `JobSpec`, `Container`, `ModelSource`, `Hosting`, `Deployment`, `ImagePublisher`, `Output`. A new kind = a subclass plus the one place that picks it (e.g. `JobRepository.KINDS`)
- Exceptions: `commands/` and `__main__.py` hold functions, because Typer builds the CLI from them (a command parses options, calls the library, prints; small helpers shared by commands of one file may sit beside them). `runtime/` is hashed into the image tag, so editing it rebuilds every user's image; `scaffold/` is the user's code

### Config (`easy_sm/config.py`)
- Every known setting is listed in `SETTINGS` as `"section.name": Setting(type, env=..., default=...)`. Adding a setting = one line there (and a commented line in `scaffold/easy_sm.toml`)
- `Config.load(path)` rejects retired keys with a hint (`RETIRED`, e.g. `aws.profile`), unknown keys, wrong types, missing/invalid `app_name`, non-string values in any `*.env` table (`train.env`, `run.env`, `endpoint.env`). Raises `ConfigError`
- `Config.resolve(key, flag)` returns `(value, source)`; `Config.get(key, flag)` returns the value. `env` is a parameter so tests pass a dict instead of patching `os.environ`
- `app_name`: lowercase letters, digits, single hyphens, max 32 chars (it becomes the Docker image, ECR repo and SageMaker job/endpoint name prefix)
- Env overrides: `AWS_REGION`, `SAGEMAKER_ROLE`. With no region set, boto3's own (`AWS_DEFAULT_REGION`, `~/.aws`) is used
- **No profile setting**: credentials come from boto3's default chain exactly like the AWS CLI (env keys, `AWS_PROFILE`, OIDC, instance role). `easy_sm env` shows the account and credential source actually used

## Code Style

- Type hints on all parameters and return values; f-strings
- Typer options with `Annotated[..., typer.Option(..., help=...)]`; always help text
- Errors: raise a subclass of `EasySmError` (`errors.py`), which carries its exit code (1; `UsageError` 2; `StillRunning` 130). `ErrorHandlingGroup` (`handler.py`) prints it to **stderr** for every command, so commands have no `except` blocks for it. Never raise a plain `ValueError` for a user's mistake: it is treated as a bug and shows a traceback
- Imports: standard library → third-party → local, alphabetical
- **Keep AWS and Docker calls thin**: pure methods build the request (`JobSpec.request`, `Deployment.config_request`, `Container.command`, `Image.hash`); the method that sends it does nothing else. Test the pure ones

## Testing

- Plain pytest, **no mocks of SageMaker, boto3 or Docker** (decision 2026-11-03). Tests exist to explain behaviour: one idea per test, named as a sentence
- Use `tmp_path` and `monkeypatch.chdir`; pass `env={...}` dicts rather than patching the environment
- AWS behaviour is checked by running the workflow against a real account, listed in `todolist.txt`

## CI and release

- **test.yml**: on push/PR to main: `pip install -e . --group dev`, then pytest, mypy, `ruff check easy_sm/ tests/`
- **pages.yml**: on push to main touching `.github/README.md`, `scripts/build_pages.py` or itself: renders the README to one `index.html` (`markdown==3.9`) and deploys it to https://prteek.github.io/easy_sm/ (build job `contents: read`; deploy job `pages: write`, `id-token: write`)
- **publish.yml**: on `v*` tags only: `python -m build` → PyPI via **Trusted Publishing** (environment `pypi`, bound to `prteek/easy_sm` + `publish.yml`; renaming either breaks publishing) → GitHub release with the version's `CHANGELOG.md` section as notes (the build job stops first if the tag isn't `v` + `__version__`, or if the section is missing). Least-privilege job permissions, default `permissions: {}`
- **Actions are pinned to commit SHAs** with a `# vX.Y.Z` comment; Dependabot bumps them weekly. Pin new actions the same way (`git ls-remote https://github.com/OWNER/REPO refs/tags/vX.Y.Z^{}`)
- **Release**: bump `easy_sm/__init__.py` and add `## X.Y.Z - YYYY-MM-DD` to `CHANGELOG.md` in the same commit (a test fails if the current version has no section; call out anything that can break a user), commit to main, wait for CI green, then `git tag vX.Y.Z && git push origin vX.Y.Z`. A PyPI version can't be re-uploaded, so tag only after CI passes

## Git

- Do NOT include *Co-Authored-By* trailers in commit messages
- Conventional prefixes: `feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`
- Commit or push only when asked

## Skills

- **`/dev:project-docs`** (`dev` plugin): maintains `overview.txt`, `telemetry.txt` and `todolist.txt` at the repo root (no project `README.md`: the repo map is this file's "What exists" section and the user guide is `.github/README.md`, so new files are listed here)
- **`/dev:teaching-questions`** (`dev` plugin): 3 questions before a commit, on when `CLAUDE.local.md` (git-ignored) has `Teaching questions: on`

## BEFORE WRITING CODE

Explain what you're about to do and why
Break it down into steps I can follow
Wait for my OK before proceeding

## GENERAL RULES

Never generate code I can't explain
If I ask for something complex, suggest simpler alternatives
Treat every session as a teaching opportunity
Be direct. Tell me when I'm doing something wrong
