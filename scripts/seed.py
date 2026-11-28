"""Crea las tablas y recarga los datos de demostración."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import db  # noqa: E402

db.reset_db()
print("Base de datos reiniciada con datos de demostración.")
