import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import inspect

from api import models  # noqa: F401  (tabloların Base'e kaydolması için gerekli)
from api.db import Base, engine

Base.metadata.create_all(engine)

print("Oluşturulan tablolar:", inspect(engine).get_table_names())