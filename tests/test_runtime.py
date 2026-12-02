"""The runtime runs inside the image; here it is called directly with temporary folders."""

import ast
import io
import json
import sys
from pathlib import Path
from typing import Any, ClassVar
from wsgiref.util import setup_testing_defaults

import pytest

from easy_sm.init import create_project
from easy_sm.runtime import load_from
from easy_sm.runtime.run import build_command
from easy_sm.runtime.serve import make_app, worker_count
from easy_sm.runtime.train import run_training

RUNTIME_DIR = Path(__file__).parent.parent / "easy_sm" / "runtime"


def call_raw(app: Any, method: str, path: str, body: bytes = b"", content_type: str = "application/json"):
    """Send one request to a WSGI app; return (status line, headers as a dict, raw body)."""
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_TYPE": content_type,
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
    }
    setup_testing_defaults(environ)
    started: list[tuple[str, dict[str, str]]] = []
    response = app(environ, lambda status, headers: started.append((status, dict(headers))))
    status, headers = started[0]
    return status, headers, b"".join(response)


def call(app: Any, method: str, path: str, body: bytes = b"", content_type: str = "application/json"):
    """Send one request to a WSGI app; return (status line, parsed JSON body)."""
    status, _, raw = call_raw(app, method, path, body, content_type)
    return status, json.loads(raw)


def raising(error: Exception):
    """A handler that always raises this error."""

    def handler(data):
        raise error

    return handler


def answering(content_type: str, result: Any):
    """A handler with a content_type attribute that always returns this result."""

    class Handler:
        def __call__(self, data):
            return result

    Handler.content_type = content_type  # type: ignore[attr-defined]
    return Handler()


class ContractError(ValueError):
    status_code = 400


@pytest.fixture
def project(tmp_path: Path) -> Path:
    create_project(tmp_path, name="churn")
    return tmp_path


# --- train ---


def test_training_saves_the_model(project):
    code = run_training(project / "src", project / "data", project / "model", project / "failure")
    assert code == 0
    assert json.loads((project / "model" / "model.json").read_text()) == {"mean": 5.05}


def test_training_error_goes_to_the_failure_file_summary_first(project):
    (project / "data" / "train.csv").write_text("feature,target\n")  # no rows → mean of nothing
    code = run_training(project / "src", project / "data", project / "model", project / "failure")
    assert code == 1
    assert (project / "failure").read_text().startswith("ZeroDivisionError: division by zero")


# --- serve ---


def test_ping_answers_ok():
    assert call(make_app(lambda data: None), "GET", "/ping") == ("200 OK", {"status": "ok"})


def test_json_request_reaches_the_handler_parsed():
    app = make_app(lambda data: data["inputs"][0])
    assert call(app, "POST", "/invocations", b'{"inputs": [[1, 2]]}') == ("200 OK", [1, 2])


def test_csv_request_arrives_as_rows_of_strings():
    app = make_app(lambda data: data)
    assert call(app, "POST", "/invocations", b"1,2\n3,4\n", "text/csv") == (
        "200 OK",
        [["1", "2"], ["3", "4"]],
    )


def test_bad_json_is_a_400():
    status, _ = call(make_app(lambda data: data), "POST", "/invocations", b"{not json")
    assert status == "400 Bad Request"


def test_unknown_content_type_is_a_400():
    status, body = call(make_app(lambda data: data), "POST", "/invocations", b"x", "image/png")
    assert status == "400 Bad Request" and "image/png" in body["error"]


def test_unknown_route_is_a_404():
    assert call(make_app(lambda data: data), "GET", "/predict")[0] == "404 Not Found"


def test_handler_error_is_a_500_with_traceback_in_the_logs(capsys):
    def broken(data):
        raise KeyError("inputs")

    status, _ = call(make_app(broken), "POST", "/invocations", b"{}")
    assert status == "500 Internal Server Error"
    assert "KeyError: 'inputs'" in capsys.readouterr().err


def test_result_that_is_not_json_is_a_500(capsys):
    status, _ = call(make_app(lambda data: {1, 2}), "POST", "/invocations", b"{}")  # a set
    assert status == "500 Internal Server Error"
    assert "not JSON serializable" in capsys.readouterr().err


def test_exception_with_a_4xx_status_code_returns_that_status_and_its_dict():
    class Invalid(Exception):
        status_code = 422

    status, body = call(make_app(raising(Invalid({"errors": ["row 1: too big"]}))), "POST", "/invocations", b"{}")
    assert (status, body) == ("422 Unprocessable Content", {"errors": ["row 1: too big"]})


def test_client_error_with_a_message_returns_it_as_error():
    status, body = call(make_app(raising(ContractError("need 3 fields"))), "POST", "/invocations", b"{}")
    assert (status, body) == ("400 Bad Request", {"error": "need 3 fields"})


@pytest.mark.parametrize("code", [503, "400", True, 499])  # not 4xx, a string, a bool, unknown to HTTPStatus
def test_status_code_that_is_not_a_known_4xx_int_is_still_a_500(code):
    error = Exception("boom")
    error.status_code = code  # type: ignore[attr-defined]
    assert call(make_app(raising(error)), "POST", "/invocations", b"{}")[0] == "500 Internal Server Error"


def test_client_error_prints_no_traceback(capsys):
    call(make_app(raising(ContractError("bad"))), "POST", "/invocations", b"{}")
    assert capsys.readouterr().err == ""


def test_client_error_body_that_is_not_json_is_a_500(capsys):
    status, _ = call(make_app(raising(ContractError({"rows": {1, 2}}))), "POST", "/invocations", b"{}")
    assert status == "500 Internal Server Error"
    assert "not JSON serializable" in capsys.readouterr().err


def test_csv_content_type_sends_the_returned_string_as_is():
    app = make_app(answering("text/csv", "1.0,2.0,3.0\n4.0,5.0,6.0"))
    status, headers, body = call_raw(app, "POST", "/invocations", b"1,2\n", "text/csv")
    assert (status, headers["Content-Type"], body) == ("200 OK", "text/csv", b"1.0,2.0,3.0\n4.0,5.0,6.0")


def test_bytes_are_sent_unchanged():
    app = make_app(answering("application/octet-stream", b"\x00\xff"))
    assert call_raw(app, "POST", "/invocations", b"{}")[2] == b"\x00\xff"


def test_non_json_content_type_with_a_result_that_is_not_str_or_bytes_is_a_500(capsys):
    status, _ = call(make_app(answering("text/csv", [1, 2])), "POST", "/invocations", b"{}")
    assert status == "500 Internal Server Error"
    assert "must return str or bytes, not list" in capsys.readouterr().err


def test_client_error_from_a_csv_handler_is_still_json():
    class CsvHandler:
        content_type = "text/csv"

        def __call__(self, data):
            raise ContractError({"errors": ["row 1: bad"]})

    status, headers, body = call_raw(make_app(CsvHandler()), "POST", "/invocations", b"1\n", "text/csv")
    assert (status, headers["Content-Type"], json.loads(body)) == (
        "400 Bad Request", "application/json", {"errors": ["row 1: bad"]}
    )


def recording(**attributes: Any):
    """A handler with these class attributes that records the data it was called with."""

    class Handler:
        calls: ClassVar[list[Any]] = []

        def __call__(self, data):
            self.calls.append(data)
            return "ok"

    for name, value in attributes.items():
        setattr(Handler, name, value)
    return Handler()


def test_type_outside_accepts_is_a_400_and_never_reaches_the_handler():
    handler = recording(accepts=("text/csv",))
    status, body = call(make_app(handler), "POST", "/invocations", b'[["1", "2"]]')
    assert (status, body) == (
        "400 Bad Request",
        {"error": "unsupported content type 'application/json', this endpoint accepts text/csv"},
    )
    assert handler.calls == []


def test_accepted_type_reaches_the_handler_decoded():
    handler = recording(accepts=("text/csv",))
    assert call(make_app(handler), "POST", "/invocations", b"1,2\n", "text/csv")[0] == "200 OK"
    assert handler.calls == [[["1", "2"]]]


def test_without_accepts_json_and_csv_both_reach_the_handler():
    handler = recording()
    call(make_app(handler), "POST", "/invocations", b"[1]")
    call(make_app(handler), "POST", "/invocations", b"1\n", "text/csv")
    assert handler.calls == [[1], [["1"]]]


@pytest.mark.parametrize("attributes", [{}, {"accepts": ("Text/CSV",)}])
def test_media_type_matches_ignoring_case_and_parameters(attributes):
    handler = recording(**attributes)
    status, _ = call(make_app(handler), "POST", "/invocations", b"1\n", "Text/CSV; charset=utf-8")
    assert status == "200 OK" and handler.calls == [[["1"]]]


def test_accepts_as_a_bare_string_fails_at_startup():
    with pytest.raises(TypeError, match="tuple"):
        make_app(recording(accepts="text/csv"))


@pytest.mark.parametrize("accepts", [("image/png",), ()])
def test_accepts_with_a_type_easy_sm_cannot_decode_or_none_at_all_fails_at_startup(accepts):
    with pytest.raises(ValueError, match="Handler.accepts"):
        make_app(recording(accepts=accepts))


def test_type_outside_accepts_that_cannot_be_decoded_anyway_is_still_a_400():
    status, body = call(make_app(recording(accepts=("text/csv",))), "POST", "/invocations", b"x", "text/plain")
    assert status == "400 Bad Request" and "text/plain" in body["error"]


def test_sample_project_trains_then_serves(project):
    run_training(project / "src", project / "data", project / "model", project / "failure")
    handler = load_from(project / "src", "predict.py", "Handler")(str(project / "model"))
    status, body = call(make_app(handler), "POST", "/invocations", b'{"inputs": [[1], [2]]}')
    assert (status, body) == ("200 OK", [5.05, 5.05])


def test_one_worker_per_cpu_by_default():
    assert worker_count({}, 8) == 8


def test_sagemaker_model_server_workers_sets_the_worker_count():
    assert worker_count({"SAGEMAKER_MODEL_SERVER_WORKERS": "2"}, 8) == 2


def test_unknown_cpu_count_gives_one_worker():
    assert worker_count({}, None) == 1


@pytest.mark.parametrize("bad", ["0", "-1", "two"])
def test_worker_count_that_is_not_a_whole_number_of_one_or_more_is_an_error(bad):
    with pytest.raises(ValueError, match="SAGEMAKER_MODEL_SERVER_WORKERS"):
        worker_count({"SAGEMAKER_MODEL_SERVER_WORKERS": bad}, 8)


# --- run ---


def test_py_file_runs_with_python():
    assert build_command(["clean.py", "--date", "2026-11-01"]) == [
        sys.executable,
        "clean.py",
        "--date",
        "2026-11-01",
    ]


def test_other_commands_are_unchanged():
    assert build_command(["dbt", "build", "-t", "prod"]) == ["dbt", "build", "-t", "prod"]


def test_empty_command_is_an_error():
    with pytest.raises(ValueError):
        build_command([])


# --- the runtime must work without easy_sm installed ---


def test_runtime_imports_only_the_standard_library():
    for file in RUNTIME_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:  # level > 0: relative
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] in sys.stdlib_module_names, f"{file.name} imports {name}"
