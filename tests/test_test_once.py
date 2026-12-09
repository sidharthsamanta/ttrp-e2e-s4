import json

import pytest

from src import test_once as sealed


def test_frozen_model_hash_is_checked_before_opening_holdout(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    sealed.MODEL.parent.mkdir()
    sealed.MODEL.write_bytes(b"model before scoring")
    sealed.freeze()
    assert json.loads(sealed.CHOICE.read_text())["sha256"] == sealed.sha(sealed.MODEL)
    sealed.MODEL.write_bytes(b"changed after freeze")
    with pytest.raises(SystemExit, match="differs from the frozen choice"):
        sealed.test_once()
    assert not sealed.TEST_RESULT.exists()


def test_existing_result_stops_before_loading_any_data(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    sealed.TEST_RESULT.parent.mkdir()
    sealed.TEST_RESULT.write_text('{"previous_result": true}')
    original = sealed.TEST_RESULT.read_bytes()
    with pytest.raises(SystemExit, match="already been scored"):
        sealed.test_once()
    assert sealed.TEST_RESULT.read_bytes() == original
