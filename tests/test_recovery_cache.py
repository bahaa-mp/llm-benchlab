import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from benchlab.aws import Remote


def remote_with(tmp_path, keys):
    s3 = MagicMock()
    remote = SimpleNamespace(
        c={"rid": "run", "bucket": "bucket"}, folder=tmp_path, s3=s3
    )
    etag = '"' + hashlib.md5(b"abc").hexdigest() + '"'
    objects = [{"Key": "run/" + key, "Size": 3, "ETag": etag} for key in keys]
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": objects}]
    return remote


def test_partial_recovery_only_fetches_missing_or_changed_files(tmp_path):
    r = remote_with(
        tmp_path, ["same", "changed", "missing", "bundle.zip", "raw.jsonl.gz"]
    )
    dest = tmp_path / "artifacts"
    dest.mkdir()
    (dest / "same").write_bytes(b"abc")
    (dest / "changed").write_bytes(b"def")
    Remote.collect(r)
    assert {c.args[1] for c in r.s3.download_file.call_args_list} == {
        "run/changed",
        "run/missing",
    }


def test_recovery_preserves_raw_opt_in_and_path_guard(tmp_path):
    r = remote_with(tmp_path, ["raw.jsonl.gz"])
    Remote.collect(r, include_raw=True)
    r.s3.download_file.assert_called_once()
    with pytest.raises(ValueError, match="Invalid artifact"):
        Remote.collect(remote_with(tmp_path, ["../outside"]))
