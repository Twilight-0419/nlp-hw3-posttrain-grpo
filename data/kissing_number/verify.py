import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import evaluator


def verify():
    path = Path(__file__).with_name("program.py").resolve().as_posix()
    if os.name != "nt":
        return evaluator.evaluate(path)

    original = tempfile.NamedTemporaryFile

    def portable_tempfile(*args, **kwargs):
        file = original(*args, **kwargs)
        file.name = Path(file.name).as_posix()
        return file

    with patch.dict(os.environ, {"PYTHONIOENCODING": "utf-8"}), patch.object(
        tempfile, "NamedTemporaryFile", portable_tempfile
    ):
        return evaluator.evaluate(path)


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2))
    if (result["dimension"], result["validity"], result["num_points"]) != (11, 1.0, 582):
        raise SystemExit(1)
