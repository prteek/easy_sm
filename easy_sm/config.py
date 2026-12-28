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
from typing import Any, ClassVar

from easy_sm.errors import ConfigError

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

# Set by easy_sm in the training container of `train --model NAME`, so src/train.py can pick the model.
MODEL_ENV = "EASY_SM_MODEL"


@dataclass(frozen=True)
class ModelSpec:
    """One [models.NAME] table: a named variant of [train]. None means: use the [train] value."""

    name: str  # becomes a local folder and a SageMaker tag
    env: dict[str, str] = field(default_factory=dict)
    instance: str | None = None
    count: int | None = None

    SETTINGS: ClassVar[dict[str, type]] = {"env": dict, "instance": str, "count": int}
    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9]+([_-][a-z0-9]+)*")
    NAME_MAX_LENGTH: ClassVar[int] = 32

    @classmethod
    def from_table(cls, path: Path, name: str, table: Any) -> "ModelSpec":
        """Check one table of the config file at path."""
        if not cls.NAME_PATTERN.fullmatch(name) or len(name) > cls.NAME_MAX_LENGTH:
            raise ConfigError(
                f"{path}: invalid model name '{name}': use lowercase letters and digits joined by single "
                f"hyphens or underscores, at most {cls.NAME_MAX_LENGTH} characters (e.g. 'neural_net')"
            )
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: models.{name} should be a table: [models.{name}]")
        for key, value in table.items():
            expected = cls.SETTINGS.get(key)
            if expected is None:
                raise ConfigError(f"{path}: unknown setting 'models.{name}.{key}' (allowed: env, instance, count)")
            if not isinstance(value, expected):
                raise ConfigError(
                    f"{path}: 'models.{name}.{key}' should be {expected.__name__}, got {type(value).__name__}"
                )
        env = table.get("env", {})
        if not all(isinstance(v, str) for v in env.values()):
            raise ConfigError(f"{path}: models.{name}.env values must be strings, e.g. NUM_LEAVES = \"31\"")
        if MODEL_ENV in env:
            raise ConfigError(f"{path}: models.{name}.env can't set {MODEL_ENV}: easy_sm sets it to '{name}'")
        return cls(name, **table)

    @staticmethod
    def not_found(file: str, name: str, models: Mapping[str, "ModelSpec"]) -> str:
        known = ", ".join(sorted(models))
        return f"No model '{name}'. " + (
            f"Models in {file}: {known}" if known else f"Add a [models.{name}] table to {file}"
        )


@dataclass(frozen=True)
class VariantSpec:
    """One [endpoint.variants.NAME] table: one of several models behind an endpoint. Its model comes
    from a [models.NAME] or a training job, never both."""

    name: str
    model: str | None = None
    job: str | None = None
    weight: float = 1
    instance: str | None = None  # None: endpoint.instance, resolved at deploy
    count: int = 1

    SETTINGS: ClassVar[dict[str, type | tuple[type, ...]]] = {
        "model": str, "job": str, "weight": (int, float), "instance": str, "count": int,
    }  # fmt: skip
    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}")  # SageMaker's rule

    @classmethod
    def from_table(cls, path: Path, name: str, table: Any, models: Mapping[str, ModelSpec]) -> "VariantSpec":
        """Check one table of the config file at path; models are the ones it may refer to."""
        key = f"endpoint.variants.{name}"
        if not cls.NAME_PATTERN.fullmatch(name):
            raise ConfigError(
                f"{path}: invalid variant name '{name}': letters, digits and hyphens (not at the start or "
                "end), at most 63 characters (SageMaker's rule), e.g. 'control'"
            )
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: {key} should be a table: [{key}]")
        for setting, value in table.items():
            expected = cls.SETTINGS.get(setting)
            if expected is None:
                raise ConfigError(f"{path}: unknown setting '{key}.{setting}' (allowed: {', '.join(cls.SETTINGS)})")
            if isinstance(value, bool) or not isinstance(value, expected):
                wanted = "a number" if isinstance(expected, tuple) else expected.__name__
                raise ConfigError(f"{path}: '{key}.{setting}' should be {wanted}, got {type(value).__name__}")
        if ("model" in table) == ("job" in table):
            raise ConfigError(f"{path}: {key} needs exactly one of model or job, e.g. model = \"baseline\"")
        if "model" in table and table["model"] not in models:
            raise ConfigError(f"{path}: {key}: " + ModelSpec.not_found(path.name, table["model"], models))
        if table.get("weight", 1) < 0:
            raise ConfigError(f"{path}: '{key}.weight' must not be below 0")
        return cls(name, **table)


@dataclass(frozen=True)
class Config:
    path: Path
    values: dict[str, Any]  # only what the file sets, keyed "section.name"
    models: dict[str, ModelSpec] = field(default_factory=dict)
    variants: dict[str, VariantSpec] = field(default_factory=dict)

    # app_name becomes the Docker image name, the ECR repository and the start of SageMaker
    # job and endpoint names. SageMaker allows only letters, digits and hyphens there, Docker
    # only lowercase, and job names max 63 characters, leaving room for a timestamp and hash.
    APP_NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
    APP_NAME_MAX_LENGTH: ClassVar[int] = 32

    # --- reading the file ---

    @classmethod
    def load(cls, path: Path) -> "Config":
        """Read and check a config file."""
        if not path.is_file():
            raise ConfigError(f"{path} not found. Run 'easy_sm init' to create a project.")
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e

        # These two are tables of tables, not ordinary settings: take them out before the rest is checked.
        endpoint = data.get("endpoint")
        model_tables = data.pop("models", {})
        variant_tables = endpoint.pop("variants", {}) if isinstance(endpoint, dict) else {}
        if not isinstance(model_tables, dict):
            raise ConfigError(f"{path}: models should be tables, e.g. [models.baseline]")
        models = {name: ModelSpec.from_table(path, name, table) for name, table in model_tables.items()}
        if not isinstance(variant_tables, dict):
            raise ConfigError(f"{path}: endpoint.variants should be tables, e.g. [endpoint.variants.control]")
        variants = {
            name: VariantSpec.from_table(path, name, table, models) for name, table in variant_tables.items()
        }
        values = cls._flatten(data)
        cls._check_values(path, values)
        return cls(path, values, models, variants)

    @staticmethod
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

    @classmethod
    def _check_values(cls, path: Path, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if key in RETIRED:
                raise ConfigError(f"{path}: '{key}' {RETIRED[key]}")
            setting = SETTINGS.get(key)
            if setting is None:
                raise ConfigError(f"{path}: unknown setting '{key}'")
            if not isinstance(value, setting.type):
                raise ConfigError(f"{path}: '{key}' should be {setting.type.__name__}, got {type(value).__name__}")

        if "app_name" not in values:
            raise ConfigError(f"{path}: app_name is missing")
        cls.check_app_name(values["app_name"])

        for key, value in values.items():
            if key.endswith(".env") and not all(isinstance(v, str) for v in value.values()):
                raise ConfigError(f"{path}: {key} values must be strings, e.g. DEBUG = \"true\"")
        if MODEL_ENV in values.get("train.env", {}):
            raise ConfigError(f"{path}: train.env can't set {MODEL_ENV}: easy_sm sets it from train --model")

    @classmethod
    def check_app_name(cls, name: str) -> None:
        if not cls.APP_NAME_PATTERN.fullmatch(name) or len(name) > cls.APP_NAME_MAX_LENGTH:
            raise ConfigError(
                f"Invalid app_name '{name}': use lowercase letters, digits and single hyphens, "
                f"at most {cls.APP_NAME_MAX_LENGTH} characters (e.g. 'churn-model')"
            )

    # --- asking for settings ---

    def resolve(self, key: str, flag: Any = None, env: Mapping[str, str] = os.environ) -> tuple[Any, str]:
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

    def required_role(self) -> str:
        """The IAM role SageMaker runs as. Only cloud commands need one."""
        role = self.get("aws.role")
        if not role:
            raise ConfigError("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
        return role

    def for_model(self, name: str) -> "Config":
        """This config with [models.NAME] folded into [train]: its instance and count replace
        the train values, its env is merged over train.env, and EASY_SM_MODEL names the model."""
        if name not in self.models:
            raise ConfigError(ModelSpec.not_found(self.path.name, name, self.models))
        model = self.models[name]
        values = dict(self.values)
        if model.instance is not None:
            values["train.instance"] = model.instance
        if model.count is not None:
            values["train.count"] = model.count
        values["train.env"] = {**(self.values.get("train.env") or {}), **model.env, MODEL_ENV: name}
        return replace(self, values=values)
