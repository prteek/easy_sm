"""Read easy_sm.toml and work out each setting's value.

A setting's value comes from the first of these that has one:
command-line flag → environment variable → easy_sm.toml → built-in default.
"""

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

CONFIG_FILE = "easy_sm.toml"


@dataclass(frozen=True)
class Setting:
    type: type
    env: str | None = None  # environment variable that overrides the file
    default: Any = None


# Every setting easy_sm knows, as "section.name". Anything else in the file is an error,
# so a typo like `instnace` fails loudly instead of being silently ignored.
SETTINGS: dict[str, Setting] = {
    "app_name": Setting(str),
    "aws.region": Setting(str, env="AWS_REGION"),
    "aws.role": Setting(str, env="SAGEMAKER_ROLE"),
    "train.instance": Setting(str, default="ml.m5.large"),
    "train.count": Setting(int, default=1),
    "train.input": Setting(str),
    "train.output": Setting(str),
    "train.timeout": Setting(str, default="24h"),
    "train.env": Setting(dict),  # environment variables of the training container
    "run.instance": Setting(str, default="ml.t3.medium"),
    "run.timeout": Setting(str, default="24h"),
    "run.env": Setting(dict),
    "run.input": Setting(str),  # S3 folder copied to /opt/ml/processing/input
    "run.output": Setting(str),  # S3 folder that /opt/ml/processing/output is uploaded to
    "endpoint.name": Setting(str),
    "endpoint.instance": Setting(str, default="ml.m5.large"),
    "endpoint.serverless": Setting(bool, default=False),
    "endpoint.memory": Setting(int, default=2048),
    "endpoint.concurrency": Setting(int, default=5),
    "endpoint.env": Setting(dict),  # environment variables of the serving container
}
SECTIONS = {key.split(".")[0] for key in SETTINGS if "." in key}

# Settings that existed once: a typo-style "unknown setting" error would confuse, so say what changed.
RETIRED = {
    "aws.profile": "was removed in 2.0: credentials come from your environment like the AWS CLI "
    "(AWS_PROFILE, access keys, OIDC). Delete this line and set AWS_PROFILE instead.",
}

# app_name becomes the Docker image name, the ECR repository and the start of SageMaker
# job and endpoint names. SageMaker allows only letters, digits and hyphens there, Docker
# only lowercase, and job names max 63 characters, leaving room for a timestamp and hash.
APP_NAME_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
APP_NAME_MAX_LENGTH = 32

# [models.NAME] tables: named variants of [train]. NAME becomes a local folder and a SageMaker tag.
MODEL_SETTINGS = {"env": dict, "instance": str, "count": int}
MODEL_NAME_PATTERN = re.compile(r"[a-z0-9]+([_-][a-z0-9]+)*")
MODEL_NAME_MAX_LENGTH = 32
# Set by easy_sm in the training container of `train --model NAME`, so src/train.py can pick the model.
MODEL_ENV = "EASY_SM_MODEL"

# [endpoint.variants.NAME] tables: several models behind one endpoint (endpoints deploy --variants).
VARIANT_SETTINGS: dict[str, type | tuple[type, ...]] = {
    "model": str, "job": str, "weight": (int, float), "instance": str, "count": int,
}
VARIANT_NAME_PATTERN = re.compile(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}")  # SageMaker's VariantName rule


class ConfigError(Exception):
    """easy_sm.toml is missing or invalid."""


@dataclass(frozen=True)
class Config:
    path: Path
    values: dict[str, Any]  # only what the file sets, keyed "section.name"
    models: dict[str, dict[str, Any]] = field(default_factory=dict)  # [models.NAME] tables
    variants: dict[str, dict[str, Any]] = field(default_factory=dict)  # [endpoint.variants.NAME] tables

    def resolve(
        self, key: str, flag: Any = None, env: Mapping[str, str] = os.environ
    ) -> tuple[Any, str]:
        """Return (value, where it came from) for a setting."""
        setting = SETTINGS[key]
        if flag is not None:
            return flag, "flag"
        if setting.env and env.get(setting.env):
            return env[setting.env], setting.env
        if key in self.values:
            return self.values[key], self.path.name
        return setting.default, "default"

    def get(self, key: str, flag: Any = None) -> Any:
        """Return just the value of a setting."""
        return self.resolve(key, flag)[0]

    def for_model(self, name: str) -> "Config":
        """This config with [models.NAME] folded into [train]: its instance and count replace
        the train values, its env is merged over train.env, and EASY_SM_MODEL names the model."""
        if name not in self.models:
            raise ConfigError(_no_model(self.path.name, name, self.models))
        model = self.models[name]
        values = dict(self.values)
        for key in ("instance", "count"):
            if key in model:
                values[f"train.{key}"] = model[key]
        values["train.env"] = {**(self.values.get("train.env") or {}), **model.get("env", {}), MODEL_ENV: name}
        return replace(self, values=values)


def check_app_name(name: str) -> None:
    if not APP_NAME_PATTERN.fullmatch(name) or len(name) > APP_NAME_MAX_LENGTH:
        raise ConfigError(
            f"Invalid app_name '{name}': use lowercase letters, digits and single hyphens, "
            f"at most {APP_NAME_MAX_LENGTH} characters (e.g. 'churn-model')"
        )


def load(path: Path) -> Config:
    """Read and check a config file."""
    if not path.is_file():
        raise ConfigError(f"{path} not found. Run 'easy_sm init' to create a project.")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e

    models = _load_models(path, data.pop("models", {}))
    endpoint = data.get("endpoint")
    variants = _load_variants(path, endpoint.pop("variants", {}) if isinstance(endpoint, dict) else {}, models)
    values = _flatten(data)
    for key, value in values.items():
        if key in RETIRED:
            raise ConfigError(f"{path}: '{key}' {RETIRED[key]}")
        setting = SETTINGS.get(key)
        if setting is None:
            raise ConfigError(f"{path}: unknown setting '{key}'")
        if not isinstance(value, setting.type):
            raise ConfigError(
                f"{path}: '{key}' should be {setting.type.__name__}, got {type(value).__name__}"
            )

    if "app_name" not in values:
        raise ConfigError(f"{path}: app_name is missing")
    check_app_name(values["app_name"])

    for key, value in values.items():
        if key.endswith(".env") and not all(isinstance(v, str) for v in value.values()):
            raise ConfigError(f"{path}: {key} values must be strings, e.g. DEBUG = \"true\"")
    if MODEL_ENV in values.get("train.env", {}):
        raise ConfigError(f"{path}: train.env can't set {MODEL_ENV}: easy_sm sets it from train --model")

    return Config(path, values, models, variants)


def _no_model(file: str, name: str, models: Mapping[str, Any]) -> str:
    known = ", ".join(sorted(models))
    return f"No model '{name}'. " + (f"Models in {file}: {known}" if known else f"Add a [models.{name}] table to {file}")


def _load_variants(path: Path, tables: Any, models: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Check the [endpoint.variants.NAME] tables; return them with weight and count defaulting to 1.
    instance is left out when not set: it defaults to endpoint.instance, resolved at deploy."""
    if not isinstance(tables, dict):
        raise ConfigError(f"{path}: endpoint.variants should be tables, e.g. [endpoint.variants.control]")
    variants: dict[str, dict[str, Any]] = {}
    for name, table in tables.items():
        key = f"endpoint.variants.{name}"
        if not VARIANT_NAME_PATTERN.fullmatch(name):
            raise ConfigError(
                f"{path}: invalid variant name '{name}': letters, digits and hyphens (not at the start or "
                "end), at most 63 characters (SageMaker's rule), e.g. 'control'"
            )
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: {key} should be a table: [{key}]")
        for setting, value in table.items():
            expected = VARIANT_SETTINGS.get(setting)
            if expected is None:
                raise ConfigError(f"{path}: unknown setting '{key}.{setting}' (allowed: {', '.join(VARIANT_SETTINGS)})")
            if isinstance(value, bool) or not isinstance(value, expected):
                raise ConfigError(f"{path}: '{key}.{setting}' should be {_type_name(expected)}, got {type(value).__name__}")
        if ("model" in table) == ("job" in table):
            raise ConfigError(f"{path}: {key} needs exactly one of model or job, e.g. model = \"baseline\"")
        if "model" in table and table["model"] not in models:
            raise ConfigError(f"{path}: {key}: " + _no_model(path.name, table["model"], models))
        if table.get("weight", 1) < 0:
            raise ConfigError(f"{path}: '{key}.weight' must not be below 0")
        variants[name] = {"weight": 1, "count": 1, **table}
    return variants


def _type_name(expected: type | tuple[type, ...]) -> str:
    return "a number" if isinstance(expected, tuple) else expected.__name__


def _load_models(path: Path, tables: Any) -> dict[str, dict[str, Any]]:
    """Check the [models.NAME] tables and return them as {NAME: {setting: value}}."""
    if not isinstance(tables, dict):
        raise ConfigError(f"{path}: models should be tables, e.g. [models.baseline]")
    for name, model in tables.items():
        if not MODEL_NAME_PATTERN.fullmatch(name) or len(name) > MODEL_NAME_MAX_LENGTH:
            raise ConfigError(
                f"{path}: invalid model name '{name}': use lowercase letters and digits joined by single "
                f"hyphens or underscores, at most {MODEL_NAME_MAX_LENGTH} characters (e.g. 'neural_net')"
            )
        if not isinstance(model, dict):
            raise ConfigError(f"{path}: models.{name} should be a table: [models.{name}]")
        for key, value in model.items():
            expected = MODEL_SETTINGS.get(key)
            if expected is None:
                raise ConfigError(f"{path}: unknown setting 'models.{name}.{key}' (allowed: env, instance, count)")
            if not isinstance(value, expected):
                raise ConfigError(
                    f"{path}: 'models.{name}.{key}' should be {expected.__name__}, got {type(value).__name__}"
                )
        env = model.get("env", {})
        if not all(isinstance(v, str) for v in env.values()):
            raise ConfigError(f"{path}: models.{name}.env values must be strings, e.g. NUM_LEAVES = \"31\"")
        if MODEL_ENV in env:
            raise ConfigError(f"{path}: models.{name}.env can't set {MODEL_ENV}: easy_sm sets it to '{name}'")
    return tables


def _flatten(data: dict[str, Any]) -> dict[str, Any]:
    """{"train": {"instance": "x"}} → {"train.instance": "x"}. Only known sections are opened,
    so a table value such as run.env stays a dict."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        if key in SECTIONS and isinstance(value, dict):
            for name, inner in value.items():
                flat[f"{key}.{name}"] = inner
        else:
            flat[key] = value
    return flat
