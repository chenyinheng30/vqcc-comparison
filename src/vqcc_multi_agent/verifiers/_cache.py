"""User-local cache of successful verification results."""

import hashlib
import json
import os
import sys
import tempfile
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def namespace(source: str) -> str | None:
    try:
        module = Path(source).resolve()
        files = [Path(__file__), module]
        files.extend(sorted((module.parent / "scoreinfra").glob("*.py")))
        versions = [version(name) for name in ("kickmix", "numpy", "scipy")]
        digest = hashlib.sha256(
            json.dumps([1, module.parent.name, sys.version, versions]).encode()
        )
        for path in files:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()
    except (OSError, PackageNotFoundError):
        return None


def _encode(value):
    if isinstance(value, Fraction):
        return {"fraction": value.as_integer_ratio()}
    if type(value) is np.ndarray and value.dtype.kind in "biuf":
        data = np.ascontiguousarray(value)
        return [value.dtype.str, value.shape, hashlib.sha256(data).hexdigest()]
    raise TypeError("Unsupported cache input")


def key(namespace: str | None, *inputs, max_workers: int | None = None) -> str | None:
    if namespace is None or (
        max_workers is not None and (type(max_workers) is not int or max_workers <= 0)
    ):
        return None
    try:
        payload = json.dumps([namespace, inputs], default=_encode, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()
    except (ValueError, TypeError, BufferError):
        return None


def _json_native(value) -> bool:
    if type(value) is dict:
        return all(
            type(name) is str and _json_native(item) for name, item in value.items()
        )
    if type(value) is list:
        return all(_json_native(item) for item in value)
    return value is None or type(value) in (str, bool, int, float)


def _path(key: str) -> Path:
    if not key or Path(key).name != key:
        raise ValueError("Invalid cache key")
    root = Path(os.environ.get("XDG_CACHE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".cache"
    return root / "vqcc-multi-agent" / "verifiers" / f"{key}.json"


def _checksum(key: str, result: dict) -> str:
    payload = json.dumps(result, allow_nan=False)
    return hashlib.sha256((key + payload).encode()).hexdigest()


def lookup(key: str | None) -> dict | None:
    if key is None:
        return None
    try:
        entry = json.loads(_path(key).read_text(encoding="utf-8"))
        result = entry["result"]
        if (
            isinstance(result, dict)
            and result.get("status") == "PASS"
            and entry["checksum"] == _checksum(key, result)
        ):
            return result
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        pass
    return None


def store(key: str | None, result: dict) -> None:
    if key is None or result.get("status") != "PASS" or not _json_native(result):
        return
    try:
        path = _path(key)
        entry = {"result": result, "checksum": _checksum(key, result)}
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(entry, stream, allow_nan=False)
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, RuntimeError, ValueError, TypeError):
        pass
