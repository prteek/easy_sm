---
name: easy_sm
description: Train, run and deploy this project on AWS SageMaker with the easy_sm CLI. Use when asked to train a model, run a script or command as a SageMaker job, deploy or call an endpoint, check jobs or logs, or try any of these locally in Docker.
---

# easy_sm

easy_sm runs this project's code (`src/`) in one Docker image, locally (`--local`) or on SageMaker. Settings live in `easy_sm.toml`; check what will be used with `easy_sm env`.

## Rules

- **Run `--dry-run` first** for `train`, `run`, `push` and `endpoints deploy`. It prints the exact SageMaker request (or docker command) as JSON and changes nothing. Show it to the user before anything that costs money.
- Ask the user before `endpoints delete`, `endpoints traffic`, `endpoints rollback` and `jobs cancel`: they act immediately, with no confirmation prompt, and traffic and rollback change what live callers get.
- Never put AWS credentials in `easy_sm.toml`. They come from the environment, like the AWS CLI. `easy_sm env` shows the account and credential source in use; check it before cloud work.
- stdout carries only data (a tag, a path, a job or endpoint name, a response, JSON); messages, progress and logs go to stderr. Capture results with `$(...)`.
- Use `--format json` on `env`, `jobs ls`, `jobs inspect`, `endpoints ls` and `endpoints describe` to read results.
- Cloud jobs can take minutes to hours. For long jobs use `--no-wait`, then check with `easy_sm jobs inspect <job> --format json` or `easy_sm jobs logs <job>`.

## Workflow

```bash
easy_sm env                                   # settings, image tag, AWS account
easy_sm train --local                         # train in Docker on data/; prints the model folder
easy_sm run --local clean.py --date 2026-11-01
easy_sm endpoints serve --local --port 8765   # foreground; Ctrl-C stops it
easy_sm endpoints invoke --local --port 8765 -d '{"inputs": [[1.0]]}'

easy_sm data upload                           # data/ → S3; prints the S3 folder
easy_sm train --dry-run                       # check the request first
easy_sm train                                 # prints the job name, streams logs, exit 1 on failure
easy_sm run --instance ml.m5.xlarge clean.py
easy_sm endpoints deploy --latest --dry-run
easy_sm endpoints deploy --latest             # newest completed job's model AND the image it trained with
easy_sm train --model lightgbm                # one of several models: [models.lightgbm] in easy_sm.toml
easy_sm endpoints deploy --model lightgbm     # newest completed job of that model
easy_sm endpoints invoke -d @sample.json
easy_sm endpoints deploy --variants --dry-run # several models on one endpoint: [endpoint.variants.NAME]
easy_sm endpoints invoke --variant treatment -d @sample.json
easy_sm endpoints traffic --weight control=50 --weight treatment=50   # ask the user first
easy_sm endpoints rollback                    # back to the config before the last deploy; ask first
easy_sm jobs ls --format json
easy_sm endpoints delete <name>               # ask the user first
```

## Commands

| Command | Does | Prints (stdout) |
|---|---|---|
| `init [PATH] [--name]` | Create a project; never overwrites | created files |
| `env [--format json]` | Settings, sources, image tag, AWS account | table or JSON |
| `build` | Build the image if the code changed | image tag |
| `dockerfile` | The Dockerfile easy_sm generates; `> Dockerfile` to customise it (e.g. `apt-get install make`). Check first that no `Dockerfile` exists: `>` overwrites | Dockerfile text |
| `push [--dry-run]` | Build and push to ECR if missing | ECR image URI |
| `train [--local] [--model NAME] [--input] [--output] [--instance] [--count] [--timeout] [--no-wait] [-q] [--dry-run]` | Calls `train(input_dir, model_dir)` in `src/train.py`; `--model` applies `[models.NAME]` | job name (cloud) or model folder (local) |
| `run [options] COMMAND...` | Any command from `src/`; `x.py` runs with python. Options go before the command | job name (cloud) |
| `endpoints deploy [NAME] --latest \| --model NAME \| --job JOB \| --tarball S3 \| --variants [--dry-run]` | Create or update an endpoint; fails if it rolls back. `--model`: newest completed job of that model. `--variants`: one variant per `[endpoint.variants.NAME]` | endpoint name |
| `endpoints invoke [NAME] [--local] [--variant V] -d DATA\|@file` | One prediction request; `--variant` sends it to that variant, not by weight | response body |
| `endpoints traffic [NAME] --weight V=N ...` | Change variant weights in place (no new instances); unnamed variants keep theirs | endpoint name |
| `endpoints rollback [NAME]` | Back to the config the endpoint had before its last deploy (that config's weights). Each run goes back one more deploy; no undo. Not after a failed deploy: SageMaker already put the endpoint back | endpoint name |
| `endpoints serve --local [--port] [--model NAME]` | Local endpoint for the model from `train --local [--model NAME]` | nothing |
| `endpoints ls`, `endpoints describe [NAME]` | Endpoint status, size, model, image; with variants, each one's share of traffic and its own lines | table or JSON |
| `endpoints delete NAME [--delete-config]` | Delete at once, no prompt | what was deleted |
| `jobs ls [-n N] [-q]` | This app's jobs, newest first | table, names (`-q`) or JSON |
| `jobs inspect JOB`, `jobs logs JOB [-f]` | Details and failure reason; log lines | details, log lines |
| `jobs cancel JOB` | Stop a running job | job name |
| `jobs artifacts JOB` | `model.tar.gz` of a completed training job | S3 path |
| `data upload [DIR] [S3]` | Upload a folder (hidden files skipped) | S3 folder |
| `skill [PATH]` | Write this guide to `.claude/skills/easy_sm/SKILL.md`; never overwrites | path written |

## Exit codes

0 done · 1 a check or the job failed (reason on stderr) · 2 the command was called wrongly · 130 Ctrl-C while following a cloud job (the job keeps running) · `run --local` passes through the command's own exit code.

## Your code

- `src/train.py`: `train(input_dir: str, model_dir: str) -> None`. Read data from `input_dir`, save everything needed for prediction into `model_dir`. An exception fails the job and becomes its failure reason.
- `src/predict.py`: `class Handler`, created once as `Handler(model_dir)`, called as `handler(data)` per request. JSON requests arrive parsed; CSV arrives as a list of rows of strings. Return something JSON-serialisable (e.g. `.tolist()`, not a numpy array).
  - To reject a bad request with a 4xx instead of a 500, raise any exception with a class attribute `status_code` (an int 4xx code Python's `http.HTTPStatus` knows, e.g. 400 or 422). The body is the exception's single dict/list argument, else `{"error": "<message>"}`, always JSON, and no traceback is logged. Nothing is imported from easy_sm.
  - To answer in another format, set the class attribute `content_type` (e.g. `"text/csv"`); `__call__` must then return `str` (sent as UTF-8) or `bytes`. Only exactly `"application/json"` (the default) is JSON-encoded.
  - To accept only some request types, set the class attribute `accepts`, a tuple such as `("text/csv",)`. Any other type gets 400 `{"error": "unsupported content type ..."}` before the body is decoded, so the Handler isn't called. Entries must be `application/json` or `text/csv`; a bare string or another type stops the container at start. Without it, both types reach the Handler. Media types match ignoring case and parameters (`Text/CSV; charset=utf-8` is `text/csv`).
  - Any other exception, or a result that can't be encoded, is a 500 with the traceback in the endpoint logs.
- Environment variables for the containers: `env = { KEY = "value" }` under `[train]`, `[run]` or `[endpoint]` in `easy_sm.toml` (values must be strings). They apply with `--local` too; `jobs inspect` and `endpoints describe` show the names only. `SAGEMAKER_MODEL_SERVER_WORKERS` in `[endpoint] env` sets the number of serving workers (default one per CPU; each loads its own copy of the model).
- Several models, one project: add a `[models.NAME]` table per model to `easy_sm.toml` with any of `env`, `instance`, `count`. `train --model NAME` uses them over `[train]` (env is merged) and sets `EASY_SM_MODEL=NAME` in the training container, so `src/train.py` can pick the implementation, e.g. `MODELS[os.environ["EASY_SM_MODEL"]].train(input_dir, model_dir)`. Serving gets no `EASY_SM_MODEL`: save what `Handler` needs to know (which model, preprocessing) into `model_dir`. Locally each model trains into `.easy_sm/models/NAME/`. Cloud training jobs are tagged `easy_sm:model` and `easy_sm:git-commit` (`-dirty` if `src/`, `pyproject.toml`, `uv.lock`, `Dockerfile` or the config file had uncommitted or untracked changes; other files don't count); `jobs inspect` shows both.
- Several models on one endpoint (A/B tests): one `[endpoint.variants.NAME]` table per variant in `easy_sm.toml`, with `model = "NAME"` (newest completed job of `[models.NAME]`) or `job = "JOB"`, plus optional `weight` (default 1, relative: 80 and 20 mean 80% and 20%), `instance` (default `endpoint.instance`) and `count` (default 1). Variant names: letters, digits, hyphens. Up to 10. Not with serverless. Weighted routing is per request, not per customer: for sticky assignment the caller picks with `invoke --variant` (SageMaker `TargetVariant`).
- Dependencies: `uv add <package>`; the image installs them from `uv.lock`. Python CLI tools (e.g. dbt) installed this way work with `easy_sm run`.
- System tools (make, git, …): `easy_sm dockerfile > Dockerfile` (only if none exists), add an `apt-get install` line after `FROM`, keep the rest. Only `pyproject.toml`, `uv.lock`, `src/` and `runtime/` can be copied into the image.
