# Changelog

What changed in each release of easy_sm, newest first. The GitHub release for a version shows its section from this file.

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
