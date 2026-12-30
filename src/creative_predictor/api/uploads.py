"""Vídeos enviados pela tela, guardados em disco para a extração."""

from pathlib import Path

from creative_predictor import config
from creative_predictor.files import sha256, write_atomic

UPLOADS_DIR = config.INTERIM_DIR / "uploads"


def save_upload(data: bytes, name: str, root: Path = UPLOADS_DIR) -> Path:
    """Grava o vídeo com nome pelo conteúdo: o mesmo vídeo não se repete."""
    path = root / f"{sha256(data)[:16]}{Path(name).suffix.lower()}"
    if not path.is_file():
        write_atomic(path, lambda tmp: tmp.write_bytes(data))
    return path
