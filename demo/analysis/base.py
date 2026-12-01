from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import pandas as pd

@dataclass
class AnalysisPlugin:
    key: str
    title: str
    description: str
    filename_keywords: tuple[str, ...] = ()
    metric_columns: tuple[str, ...] = ()

    def matches(self, path: Path) -> bool:
        name = str(path).lower()
        return any(token.lower() in name for token in self.filename_keywords)

    def load_tables(self, paths: list[Path]) -> list[tuple[Path, pd.DataFrame]]:
        tables = []
        for path in paths:
            if path.suffix.lower() != ".csv" or not self.matches(path):
                continue
            try:
                tables.append((path, pd.read_csv(path)))
            except Exception:
                continue
        return tables
