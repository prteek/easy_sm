"""`python -m runtime serve`: answer SageMaker's /ping and /invocations with the user's Handler.

The app is plain WSGI (the standard interface between Python web servers and apps),
so it needs no web framework. In the image it runs under gunicorn.
"""

import csv
import io
import json
import os
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from http import HTTPStatus
from typing import Any

from . import MODEL_DIR, SRC_DIR, load_from

WSGIApp = Callable[[dict[str, Any], Callable[..., Any]], Iterable[bytes]]

JSON = "application/json"
DECODABLE = (JSON, "text/csv")  # the request types decode() understands
CLIENT_ERRORS = {s.value for s in HTTPStatus if 400 <= s.value <= 499}  # the 4xx codes Python knows
PREDICTION_FAILED = {"error": "prediction failed, see the endpoint logs"}


def make_app(handler: Callable[[Any], Any]) -> WSGIApp:
    """Build the WSGI app around one handler (the user's Handler instance).

    A Handler may set `content_type` (e.g. "text/csv") to answer in that format: its result must
    then be str (sent as UTF-8) or bytes. It may raise an exception with an int `status_code`
    in 4xx to reject the request with that status instead of a 500. It may set `accepts`
    (e.g. ("text/csv",)) to answer any other request type with 400 before decoding it.
    """
    out_type = getattr(handler, "content_type", JSON)
    accepts = accepted_types(handler)  # a mistake here fails when the container starts

    def app(environ: dict[str, Any], start_response: Callable[..., Any]) -> Iterable[bytes]:
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]

        if method == "GET" and path == "/ping":  # SageMaker's health check
            return respond_json(start_response, 200, {"status": "ok"})

        if method == "POST" and path == "/invocations":  # one prediction request
            length = int(environ.get("CONTENT_LENGTH") or 0)
            body = environ["wsgi.input"].read(length)
            content_type = media_type(environ.get("CONTENT_TYPE"))
            if accepts is not None and content_type not in accepts:
                return respond_json(start_response, 400, {
                    "error": f"unsupported content type '{content_type}', this endpoint accepts {', '.join(accepts)}"
                })  # fmt: skip
            try:
                data = decode(body, content_type)
            except ValueError as e:  # bad JSON or an unsupported content type
                return respond_json(start_response, 400, {"error": str(e)})
            try:
                result = handler(data)
                body = to_json(result) if out_type == JSON else as_bytes(result)
            except Exception as e:  # noqa: BLE001 - any error in user code must become a 500...
                if status := client_error_status(e):  # ...unless it asks for a 4xx on purpose
                    return client_error(start_response, status, e)
                traceback.print_exc(file=sys.stderr)  # the details go to the logs
                return respond_json(start_response, 500, PREDICTION_FAILED)
            return respond(start_response, 200, body, out_type)

        return respond_json(start_response, 404, {"error": f"no route {method} {path}"})

    return app


def accepted_types(handler: Any) -> tuple[str, ...] | None:
    """The Handler's `accepts` as lower-case media types, or None to accept every decodable type."""
    accepts = getattr(handler, "accepts", None)
    if accepts is None:
        return None
    if isinstance(accepts, str):  # "text" in "text/csv" would be a substring match
        raise TypeError(f"Handler.accepts must be a tuple such as ('{accepts}',), not a string")
    if not all(isinstance(t, str) for t in accepts):
        raise TypeError(f"Handler.accepts must hold media type strings, got {accepts!r}")
    types = tuple(t.strip().lower() for t in accepts)
    if not types:
        raise ValueError("Handler.accepts is empty, so every request would be rejected")
    if unknown := [t for t in types if t not in DECODABLE]:
        raise ValueError(f"Handler.accepts has {unknown}; easy_sm can decode {', '.join(DECODABLE)}")
    return types


def media_type(header: str | None) -> str:
    """'Text/CSV; charset=utf-8' → 'text/csv'. No header means JSON."""
    return (header or JSON).split(";")[0].strip().lower()


def decode(body: bytes, content_type: str) -> Any:
    """Request body → Python data: JSON is parsed, CSV becomes a list of rows of strings."""
    if content_type == "application/json":
        return json.loads(body)  # json.JSONDecodeError is a ValueError
    if content_type == "text/csv":
        return list(csv.reader(io.StringIO(body.decode())))
    raise ValueError(f"unsupported content type '{content_type}', use application/json or text/csv")


def client_error_status(e: Exception) -> int | None:
    """The 4xx status an exception asks for with `status_code`, or None (then it's a 500)."""
    status = getattr(e, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool) and status in CLIENT_ERRORS:
        return status
    return None


def error_payload(e: Exception) -> Any:
    """The JSON body for a client error: the dict or list it was raised with, else its message."""
    if len(e.args) == 1 and isinstance(e.args[0], (dict, list)):
        return e.args[0]
    return {"error": str(e)}


def client_error(start_response: Callable[..., Any], status: int, e: Exception) -> list[bytes]:
    """Answer a 4xx raised on purpose: no traceback. An error body that isn't JSON is a 500."""
    try:
        body = to_json(error_payload(e))
    except Exception:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        return respond_json(start_response, 500, PREDICTION_FAILED)
    return respond(start_response, status, body, JSON)


def to_json(value: Any) -> bytes:
    return json.dumps(value).encode()


def as_bytes(result: Any) -> bytes:
    """A non-JSON result: str is sent as UTF-8, bytes as is."""
    if isinstance(result, str):
        return result.encode()
    if isinstance(result, bytes):
        return result
    raise TypeError(f"Handler has content_type set, so it must return str or bytes, not {type(result).__name__}")


def respond(start_response: Callable[..., Any], status: int, body: bytes, content_type: str) -> list[bytes]:
    start_response(
        f"{status} {HTTPStatus(status).phrase}",
        [("Content-Type", content_type), ("Content-Length", str(len(body)))],
    )
    return [body]


def respond_json(start_response: Callable[..., Any], status: int, payload: Any) -> list[bytes]:
    return respond(start_response, status, to_json(payload), JSON)


def create() -> WSGIApp:
    """Called by gunicorn in each worker: load the model once, then serve requests."""
    handler_class = load_from(SRC_DIR, "predict.py", "Handler")
    return make_app(handler_class(str(MODEL_DIR)))


def gunicorn_command(workers: int) -> list[str]:
    # SageMaker sends requests to port 8080 and gives each one at most 60 seconds.
    return [
        sys.executable, "-m", "gunicorn",
        "--bind", "0.0.0.0:8080",
        "--workers", str(workers),
        "--timeout", "60",
        "runtime.serve:create()",
    ]  # fmt: skip


def worker_count(env: Mapping[str, str], cpus: int | None) -> int:
    """SAGEMAKER_MODEL_SERVER_WORKERS if set (a whole number >= 1), else one per CPU.

    Each worker loads its own copy of the model, and in a container os.cpu_count() can be the
    host's count, so a big model may need fewer workers than that."""
    value = env.get("SAGEMAKER_MODEL_SERVER_WORKERS")
    if value is None:
        return cpus or 1
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"SAGEMAKER_MODEL_SERVER_WORKERS must be a whole number >= 1, got '{value}'")
    return int(value)


def serve() -> None:
    """Replace this process with gunicorn: SAGEMAKER_MODEL_SERVER_WORKERS workers, else one per CPU."""
    command = gunicorn_command(worker_count(os.environ, os.cpu_count()))
    os.execvp(command[0], command)
