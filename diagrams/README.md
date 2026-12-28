# easy_sm diagrams

Open the `.excalidraw` files at [excalidraw.com](https://excalidraw.com) (File → Open) or with the Excalidraw VS Code extension. They describe easy_sm 3.1.1.

Colours: green = function, method or class, amber diamond = check, red = stops with an error, light green = success, purple = inside the container (in `23-classes`: abstract class), blue = AWS, dashed white = your code.

| File | Shows |
|---|---|
| `01-overview` | Where the code runs: your machine, the image, AWS |
| `02-workflow` | One project from `init` to a cloud job, in order |
| `03-calls-setup` | Call map for `init`, `env`, `build`, `dockerfile` |
| `04-calls-local` | Call map for `train/run --local`, `endpoints serve/invoke --local` |
| `05-calls-cloud` | Call map for `push`, cloud `train` and `run`, grouped by file |
| `06-calls-runtime` | Call map inside the image (`python -m runtime ...`) |
| `07-settings` | Loading `easy_sm.toml` and resolving a setting |
| `08-env` | What `easy_sm env` checks and prints |
| `09-init` | Creating a project |
| `10-build` | Building the image and computing its tag |
| `11-what-rebuilds` | Which changes give a new tag and which layers rebuild |
| `12-train-local` | `train --local`, including the failure file |
| `13-run` | `run`, local and cloud, down to `execvp` |
| `14-serve-invoke` | A local endpoint and every response code |
| `15-push` | Pushing the image to ECR |
| `16-cloud-jobs` | Cloud `train` and `run`, from S3 check to exit code |
| `17-job-states` | SageMaker job states as easy_sm reports them |
| `18-endpoints-deploy` | `endpoints deploy` from source to `InService` on the new config |
| `19-calls-endpoints-jobs` | Call map for `endpoints`, `jobs`, `data upload`, `skill` |
| `20-jobs-data` | The checks in `jobs inspect/logs/cancel/artifacts` and `data upload` |
| `21-dry-run` | What `--dry-run` reads and what it never does |
| `22-credentials` | How AWS credentials reach a local container (names in argv, values in the environment) |
| `23-classes` | Every main class: what it is a kind of and what it works with. Start here to read the code |
| `24-traffic-rollback` | The checks in `endpoints traffic` and `rollback`, and how far each `rollback` goes back |

## Which command uses which class

| Class | init | env | build | push | train --local | run --local | serve | invoke | train | run |
|---|---|---|---|---|---|---|---|---|---|---|
| `Project` | `create` | ● | ● | ● | ● | ● | ● | cloud | ● | ● |
| `Config` | name check | ● | ● | ● | ● | ● | ● | cloud | ● | ● |
| `Image` | | tag | ● | ● | ● | ● | ● | | ● | ● |
| `ImagePublisher` | | | `build` | `publish` | `build` | `build` | `build` | | `publish` | `publish` |
| `Container` | | | | | `TrainContainer` | `RunContainer` | `ServeContainer` | | | |
| `Aws` | | ● | | ● | credentials | credentials | credentials | cloud | ● | ● |
| `S3Path` | | | | | | | | | ● | |
| `JobSpec` | | | | | | `parse_env` | | | `TrainingSpec` | `ProcessingSpec` |
| `JobLauncher`, `Job` | | | | | | | | | ● | ● |
| `PredictionTarget` | | | | | | | | `Endpoint` or `LocalEndpoint` | | |

### Endpoints, jobs and data

| Command | Calls |
|---|---|
| `endpoints deploy` | `ModelSource.from_options`, `DeploymentPlanner`, `Endpoint.deploy`, `Endpoint.wait_until_serving` |
| `endpoints traffic` | `Endpoint.set_traffic`, `Endpoint.wait_until_serving` |
| `endpoints rollback` | `Endpoint.rollback`, `Endpoint.wait_until_serving` |
| `endpoints ls`, `describe`, `delete` | `Endpoint.summaries`; `Endpoint.details`; `Endpoint.delete` |
| `jobs ls` | `JobRepository.recent`, `Job.row` |
| `jobs inspect`, `logs`, `cancel`, `artifacts` | `JobRepository.find`, then `Job.inspect_lines`; `Job.new_log_lines` or `Job.follow`; `Job.stop`; `Job.model_data` |
| `data upload` | `S3Path.upload_plan`, `S3Path.upload` |

## Where files are, in each place

| What | On your machine (`--local`) | In the container | In the cloud |
|---|---|---|---|
| Training data | `data/` (read-only mount) | `/opt/ml/input/data/training` | S3 `train.input`, copied in as channel `training` |
| Model | `.easy_sm/model/` | `/opt/ml/model` | `train.output/<job>/output/model.tar.gz` |
| Training failure | `.easy_sm/output/failure` | `/opt/ml/output/failure` | the job's `FailureReason` |
| `run` input | `data/` (read-only mount) | `/opt/ml/processing/input` | S3 `run.input`, if set |
| `run` output | `.easy_sm/output/` | `/opt/ml/processing/output` | S3 `run.output`, if set (uploaded at the end) |
| Your code | `src/` (baked into the image) | `/opt/app/src` | same image, pulled from ECR |
| easy_sm runtime | package `easy_sm/runtime/` (baked in) | `/opt/app/runtime` | same image |

## Pure methods and methods with side effects

Pure methods take inputs and return a value; they are what `tests/` checks, without mocks. Methods with side effects are kept thin and are checked by running them for real.

| File | Pure (tested) | Side effects (thin) |
|---|---|---|
| `config.py` | `Config.resolve`, `Config.get`, `Config.for_model`, `ModelSpec.from_table`, `VariantSpec.from_table` | `Config.load` (reads the file) |
| `project.py` | `Project.app_name_from_folder`, `Project.model_dir` | `Project.create`, `Project.make_local_dirs` (files), `Project.lock` (uv), `GitRepo.commit` (git) |
| `image.py` | `Image.dockerfile`, `Image.hash`, `Image.tag` | `Image.of`, `Image.write_to` (files), `Image.build` |
| `docker.py` | `Docker.build_command` | `Docker.has_image`, `Docker.build`, `Docker.run`, `Docker.push` |
| `containers.py` | `Container.command` | `Container.run` |
| `aws.py` | `S3Path.bucket`, `S3Path.key`, `ResourceName`, `Aws.credential_env` | `Aws.connect`, `Aws.account`, `S3Path.require_data`, `S3Path.ensure_bucket`, `S3Path.upload` |
| `publishing.py` | `EcrRegistry.uri` (once the account is known) | `EcrRegistry.has`, `EcrRegistry.push`, `ImagePublisher.build`, `ImagePublisher.publish` |
| `jobs.py` | `JobSpec.request`, `JobSpec.parse_timeout`, `Job.row`, `Job.inspect_lines`, `JobRepository.newest`, `JobRepository.search_request` | `Job.create`, `Job.refresh`, `Job.follow`, `Job.stop`, `JobRepository.find`, `JobRepository.recent`, `JobLauncher.start` |
| `deployment.py` | `Hosting.settings`, `Deployment.model_requests`, `Deployment.config_request`, `ModelSource.from_options` | `ModelSource.resolve` |
| `endpoints.py` | `Endpoint.invoke_request`, `Endpoint.traffic_request`, `Endpoint.rollback_target`, `Endpoint.problem_with`, `EndpointDetails.lines` | `Endpoint.deploy`, `Endpoint.wait_until_serving`, `Endpoint.set_traffic`, `Endpoint.rollback`, `Endpoint.delete`, `LocalEndpoint.invoke` |
| `runtime/` | `build_command`, `make_app`, `decode`, `respond`, `gunicorn_command` | `load_from`, `run_training`, `create`, `serve`, `run_command`, `main` (imports, files, exec) |

## Exit codes

| Code | Means | Example |
|---|---|---|
| 0 | Done | train finished; build reused an image; serve stopped with Ctrl-C |
| 1 | A check or the job failed | unknown setting, missing script, no data in S3, job Failed |
| 2 | Wrong way to call the command | cloud-only option with `--local`; serve without `--local` |
| 130 | Ctrl-C while following a cloud job | the job keeps running on SageMaker |
| N | The command's own exit code, passed through | `run --local clean.py` ending in `sys.exit(3)` exits 3 |

stdout carries only the result (a tag, a path, a job name, a response); progress, logs and errors go to stderr.

## Regenerating

The diagrams are generated from `make_diagrams.py` (needs Graphviz: `brew install graphviz`). After changing the code, update the diagram definitions in that script and run:

```bash
python3 diagrams/make_diagrams.py diagrams
```
