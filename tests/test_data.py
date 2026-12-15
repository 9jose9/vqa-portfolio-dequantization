"""The notice that tells the snapshot of the article from any other prices."""
import hashlib

import pytest

from vqaudit import data

PRICES = "Date,A,B\n2024-01-02,1.0,2.0\n2024-01-03,1.1,2.1\n"


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """A data directory with one price file and its digest."""
    content = PRICES.encode()
    (tmp_path / "prices_u5.csv").write_bytes(content)
    (tmp_path / "SHA256SUMS").write_text(
        f"{hashlib.sha256(content).hexdigest()}  prices_u5.csv\n", encoding="utf-8")
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    return tmp_path / "prices_u5.csv"


def test_the_snapshot_loads_without_a_notice(stored, capsys):
    assert data.load("u5").shape == (2, 2)
    assert capsys.readouterr().err == ""


def test_other_prices_load_with_a_notice(stored, capsys):
    stored.write_bytes(PRICES.replace("1.1", "1.2").encode())
    assert data.load("u5").shape == (2, 2)
    assert "does not match data/SHA256SUMS" in capsys.readouterr().err


def test_every_universe_has_a_digest():
    sums = (data.DATA_DIR / "SHA256SUMS").read_text(encoding="utf-8")
    assert all(f"prices_{name}.csv" in sums for name in data.UNIVERSES)
