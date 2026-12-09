from pathlib import Path

from src.score import data_sha


def test_scoring_hash_tracks_source_changes(tmp_path: Path):
    file = tmp_path / "orders.csv"
    file.write_text("ID\n1\n")
    first = data_sha(tmp_path)
    assert first == data_sha(tmp_path)
    file.write_text("ID\n2\n")
    assert first != data_sha(tmp_path)
