"""Serving code.

easy_sm creates Handler once with the folder train() saved the model into,
then calls it for every prediction request.

Optional: raise an exception with `status_code = 400` (any 4xx) to reject a bad request.
"""

import json
from pathlib import Path


class Handler:
    # The response's Content-Type. With "application/json" whatever __call__ returns is sent as
    # JSON. Any other type (e.g. "text/csv"): __call__ must return a str or bytes, sent as is.
    content_type = "application/json"
    # Request types this endpoint takes; any other gets 400. Default: application/json and text/csv.
    # accepts = ("application/json",)

    def __init__(self, model_dir: str) -> None:
        self.model = json.loads((Path(model_dir) / "model.json").read_text())

    def __call__(self, data):
        # JSON request: the parsed body, e.g. {"inputs": [[1.0], [2.0]]}
        # CSV request: a list of rows
        rows = data["inputs"] if isinstance(data, dict) else data
        return [self.model["mean"] for _ in rows]
