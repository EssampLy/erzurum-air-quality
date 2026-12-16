from __future__ import annotations

from air_quality.data import DATA_PATH, load_observations
from air_quality.db import initialize_schema, make_engine, seed_observations


def bootstrap(database_url: str | None = None, csv_path=DATA_PATH) -> int:
    frame = load_observations(csv_path)
    engine = make_engine(database_url)
    initialize_schema(engine)
    return seed_observations(engine, frame)


if __name__ == "__main__":
    count = bootstrap()
    print(f"Imported or refreshed {count} daily observations in PostgreSQL.")
