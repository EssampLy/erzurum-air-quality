from __future__ import annotations

from air_quality.db import (
    initialize_schema,
    make_engine,
    seed_hourly_observations,
)
from air_quality.hourly_data import DATA_PATH, load_hourly_observations


def bootstrap(database_url: str | None = None, workbook_path=DATA_PATH) -> int:
    frame = load_hourly_observations(workbook_path)
    engine = make_engine(database_url)
    initialize_schema(engine)
    return seed_hourly_observations(engine, frame)


if __name__ == "__main__":
    count = bootstrap()
    print(f"Imported or refreshed {count} hourly observations in PostgreSQL.")
