import air_quality.bootstrap as bootstrap_module
from air_quality.hourly_data import DATA_PATH, load_hourly_observations


def test_bootstrap_uses_bundled_workbook_and_hourly_postgres_seed(monkeypatch):
    observed = {}
    engine = object()

    original_loader = load_hourly_observations

    def load_source(path):
        observed["path"] = path
        return original_loader(path)

    monkeypatch.setattr(bootstrap_module, "load_hourly_observations", load_source)
    monkeypatch.setattr(
        bootstrap_module,
        "make_engine",
        lambda database_url: observed.setdefault("database_url", database_url)
        or engine,
    )
    monkeypatch.setattr(
        bootstrap_module,
        "initialize_schema",
        lambda actual_engine: observed.setdefault("initialized_engine", actual_engine),
    )

    def seed(actual_engine, frame):
        observed["seed_engine"] = actual_engine
        observed["seed_rows"] = len(frame)
        return 25_553

    monkeypatch.setattr(bootstrap_module, "seed_hourly_observations", seed)

    imported = bootstrap_module.bootstrap()

    assert DATA_PATH.is_file()
    assert observed["path"] == DATA_PATH
    assert observed["database_url"] is None
    assert observed["initialized_engine"] is engine
    assert observed["seed_engine"] is engine
    assert observed["seed_rows"] == 25_945
    assert imported == 25_553
