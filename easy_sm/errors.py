"""Everything easy_sm can explain going wrong. Raise one of these anywhere; handler.py prints the
message and exits with the error's own exit code."""

from typing import ClassVar


class EasySmError(Exception):
    """Ends the command with a message, not a traceback."""

    exit_code: ClassVar[int] = 1


class ConfigError(EasySmError):
    """easy_sm.toml is missing or invalid."""


class ImageError(EasySmError):
    """The project can't be made into an image: a file is missing or has no usable value."""


class DockerError(EasySmError):
    """Docker isn't there, or a docker command failed."""


class CloudError(EasySmError):
    """Something went wrong talking to AWS."""


class InvalidValue(EasySmError, ValueError):
    """A setting or option has a value that can't work."""


class UsageError(InvalidValue):
    """The command line itself is wrong: options missing or not allowed together."""

    exit_code = 2


class StillRunning(EasySmError):
    """Ctrl-C while waiting: easy_sm stopped, the work on SageMaker didn't."""

    exit_code = 130
