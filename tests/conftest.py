import pytest


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch, tmp_path):
    """No test may see the machine's own API credentials: the key file is
    pointed at a path that does not exist and the SDK's variables are unset."""
    monkeypatch.setenv("TTRPG_EXTRACT_KEY_FILE", str(tmp_path / "no-such-key-file.txt"))
    monkeypatch.setenv("TTRPG_EXTRACT_CONNECTIONS", str(tmp_path / "private" / "connections.json"))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_real_shelf(monkeypatch):
    """No test may look for PDFs in the folder the machine's own runs use."""
    monkeypatch.delenv("TTRPG_EXTRACT_PDFS", raising=False)
