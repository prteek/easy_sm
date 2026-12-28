# Changelog

What changed in each release of easy_sm, newest first. The GitHub release for a version shows its section from this file.

## 3.1.1 - 2026-12-28

The code is now organised as classes, one per concept. Commands, options, output, AWS requests, names and image tags are the same, so upgrading rebuilds nothing. If you import from easy_sm in Python: `easy_sm.cloud`, `easy_sm.local` and `easy_sm.init` are gone. Only the command line is a supported interface.

### Changed

- A missing AWS region stops `push` and `run`, and a missing IAM role stops `train` and `run`, before the image is built, not after.
- A `run --env` value longer than SageMaker's 256 characters is refused before the image is built, not after.
- An unexpected `ValueError` inside easy_sm shows its traceback instead of a one-line message, so it can be reported as the bug it is.

### Fixed

- `endpoints deploy --job ""` (e.g. from an unset shell variable) is an error. It used to deploy the newest training job.
- Ctrl-C during `endpoints deploy`, before the endpoint is touched, no longer says that the endpoint "keeps deploying".

## 3.1.0 - 2026-12-10

### Added

- Several models on one endpoint: one `[endpoint.variants.NAME]` table per variant in `easy_sm.toml`, each with `model = "NAME"` (the newest completed training job of `[models.NAME]`) or `job = "JOB"`, and optionally `weight` (default 1), `instance` (default `endpoint.instance`) and `count` (default 1). `endpoints deploy --variants` creates one SageMaker model per variant and one endpoint config holding them all, with the same wait and checks as any deploy. Variant names follow SageMaker's rule (letters, digits and hyphens); up to 10 variants; not with serverless endpoints.
- `endpoints traffic [NAME] --weight control=50 --weight treatment=50` changes variant weights in place, without new instances. Variants not named keep their weight; unknown names, negative weights and turning all traffic off are refused.
- `endpoints rollback [NAME]` puts the endpoint back on the config it had before its last deploy, then waits and checks it is in service on it. Every deploy now tags its new config with `easy_sm:previous-config`. Weights changed with `traffic` aren't kept: the earlier config's weights apply. Endpoints last deployed before 3.1.0 have no recorded config to go back to.
- `endpoints invoke --variant NAME` sends the request to that variant (SageMaker `TargetVariant`) instead of by weight.
- `endpoints describe` on an endpoint with several variants shows each one's share of traffic, then its size, model data, image and env. Endpoints with one variant show exactly what they did before.

### Changed

- Deploying now tags the new endpoint config, so it needs `sagemaker:AddTags` on endpoint configs; `endpoints rollback` needs `sagemaker:ListTags`, and `endpoints traffic` needs `sagemaker:UpdateEndpointWeightsAndCapacities`.

## 3.0.1 - 2026-12-10

### Fixed

- `--help` no longer drops words in square brackets. Typer draws help with Rich, which read them as style tags, so `train --help` said "With --model NAME,  overrides  and …" and the endpoint `NAME` help lost `[endpoint]` (since 2.0). A test now renders every command's help and checks that bracketed words appear.

## 3.0.0 - 2026-12-10

### Added

- Several models in one project: a `[models.NAME]` table in `easy_sm.toml` per model, with any of `env`, `instance` and `count`. `easy_sm train --model NAME` uses them over `[train]` (`env` is merged with `train.env`) and sets `EASY_SM_MODEL=NAME` in the training container, so `src/train.py` can choose what to train. Model names are lowercase letters and digits joined by single `-` or `_`, at most 32 characters. A misspelled `--model` lists the models that exist.
- `train --local --model NAME` saves the model to `.easy_sm/models/NAME`, so training one model no longer erases another, and `endpoints serve --local --model NAME` serves it. Without `--model`, `.easy_sm/model` is used as before.
- `endpoints deploy --model NAME` deploys the newest completed training job of that model.
- Training jobs on SageMaker are tagged `easy_sm:model` (with `--model`) and `easy_sm:git-commit`: the project's commit, ending in `-dirty` if anything training uses had uncommitted or untracked changes: `src/`, `pyproject.toml`, `uv.lock`, `Dockerfile` or the config file. Other files, such as logs or notes, don't count. Outside a git repository there is no commit tag. `jobs inspect` shows both as `model name` and `commit`.

### Breaking

- `endpoints deploy --model` now takes a model name. To deploy an S3 `model.tar.gz`, use `--tarball s3://.../model.tar.gz` (what `--model` did before). An S3 path given to `--model` fails with a message saying so.
- Starting a training job now needs `sagemaker:AddTags` on your own credentials (not the SageMaker role), because jobs are tagged with their git commit. `jobs inspect` needs `sagemaker:ListTags` and `endpoints deploy --model` needs `sagemaker:Search`. `AmazonSageMakerFullAccess` includes all three.
- `EASY_SM_MODEL` is reserved: setting it in any `env` table of `[train]` or `[models.*]` is an error.

## 2.2.0 - 2026-12-02

### Added

- A Handler can limit the request types it takes with the class attribute `accepts`, a tuple such as `accepts = ("text/csv",)`. Any other type gets 400 with `{"error": "unsupported content type '<type>', this endpoint accepts text/csv"}` before the body is decoded, so the Handler isn't called. Without `accepts`, both `application/json` and `text/csv` reach the Handler, as before. A bare string, an empty tuple or a type easy_sm can't decode stops the container when it starts, with a message saying what to fix.

### Changed

- Request content types match ignoring case and parameters, as HTTP specifies: `Text/CSV; charset=utf-8` is `text/csv`. Before, a `Text/CSV` request got 400.

## 2.1.0 - 2026-12-02

### Added

- A Handler can reject a request with a 4xx instead of a 500: raise any exception with a `status_code` attribute, such as `status_code = 400` on your own exception class. The response has that status and a JSON body: the exception's single dict or list argument, otherwise `{"error": "<message>"}`. No traceback is logged. Codes must be 4xx codes that Python's `http.HTTPStatus` knows; anything else is still a 500.
- A Handler can answer in a format other than JSON: set the class attribute `content_type`, e.g. `"text/csv"`, and return a `str` (sent as UTF-8) or `bytes` from `__call__`. Error bodies stay JSON. New projects from `easy_sm init` set `content_type = "application/json"` explicitly, so you can see where to change it.
- `SAGEMAKER_MODEL_SERVER_WORKERS` sets the number of serving workers. By default it is one per CPU, and each worker loads its own copy of the model. Inside a container the CPU count is the machine's, not the container's share, so a large model may need fewer workers.
- `env` under `[train]` and `[endpoint]` in `easy_sm.toml` sets environment variables for training jobs and endpoints, with `--local` as well as on SageMaker, as `[run] env` already did for `run`. `jobs inspect` and `endpoints describe` show the variable names, not their values.

### Changed

- Values in every `env` table must be strings, e.g. `WORKERS = "1"`, not `WORKERS = 1`.

### Breaking (in theory)

- A Handler that let an exception with an integer 4xx `status_code` attribute escape got a 500 before; it now gets that status. Check your Handler if it calls libraries whose exceptions carry `status_code`, such as HTTP clients.

## 2.0.2 - 2026-11-04

### Changed

- The README is rewritten for first-time users.

### Fixed

- When the S3 input folder of `train` is empty, the hint now names the right command: `easy_sm data upload`.

## 2.0.1 - 2026-11-04

### Added

- `easy_sm dockerfile` prints the Dockerfile easy_sm generates, with a header of rules. Save it with `easy_sm dockerfile > Dockerfile` to add system tools; a project `Dockerfile` replaces the generated one.

## 2.0.0 - 2026-11-04

A complete rewrite with no backward compatibility with 1.x: 2.0 doesn't read 1.x projects.

### Added

- Commands grouped by resource, then action: `init`, `env`, `build`, `push`, `train`, `run`, `endpoints deploy|invoke|ls|describe|delete|serve`, `jobs ls|inspect|logs|cancel|artifacts`, `data upload`, `skill`. Add `--local` to run in Docker instead of on SageMaker.
- One `easy_sm.toml` per project. A setting comes from the flag first, then the environment variable, then the file, then the built-in default.
- Your code is two functions: `train(input_dir, model_dir)` in `src/train.py` and a `Handler` class in `src/predict.py`. easy_sm ships the serving, training and run code inside the image.
- Images are tagged with a hash of your code and dependencies, so they are rebuilt only when something changes.
- `endpoints deploy --latest` serves the model and image of the newest completed training job. Serverless endpoints are supported.
- `--dry-run` on `train`, `run`, `push` and `endpoints deploy`; `--format json` on `env`, `jobs ls`, `jobs inspect`, `endpoints ls` and `endpoints describe`.
- AWS credentials come from your environment exactly as for the AWS CLI. Local containers receive them by name only, never in the command line.

### Removed

- Everything from 1.x: the `{app}.json` config, the per-project Flask server, shell scripts, the SageMaker SDK and the old command names.
