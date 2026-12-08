"""DuckDB access. The copilot only ever sees the v_* views (no PII columns)."""
from pathlib import Path

import duckdb

from . import config

ALLOWED_VIEWS = {
    "v_dts",
    "v_meters",
    "v_interval_reads",
    "v_dt_interval_reads",
    "v_daily_comm",
    "v_events",
    "v_meter_daily",
    "v_dt_daily",
}

# Base tables are never exposed to the copilot. `consumers` holds synthetic PII
# (name, phone, address) purely to prove the guard keeps it away from the LLM.
VIEW_DDL = [
    """
    CREATE OR REPLACE VIEW v_dts AS
    SELECT dt_id, feeder_id, substation, division, circle, capacity_kva
    FROM dts
    """,
    # consumer_ref is a one-way hash; name/phone/address are not selectable.
    """
    CREATE OR REPLACE VIEW v_meters AS
    SELECT m.meter_id,
           substr(md5(m.consumer_id), 1, 10) AS consumer_ref,
           m.dt_id, d.feeder_id, d.circle, d.division,
           m.consumer_category, m.sanctioned_load_kw, m.phase,
           m.comm_type, m.installed_on
    FROM meters m JOIN dts d USING (dt_id)
    """,
    """
    CREATE OR REPLACE VIEW v_interval_reads AS
    SELECT meter_id, ts, kwh, voltage_v FROM reads
    """,
    """
    CREATE OR REPLACE VIEW v_dt_interval_reads AS
    SELECT dt_id, ts, kwh FROM dt_reads
    """,
    """
    CREATE OR REPLACE VIEW v_daily_comm AS
    SELECT meter_id, read_date, intervals_received,
           round(100.0 * intervals_received / 48, 1) AS comm_success_pct
    FROM daily_comm
    """,
    """
    CREATE OR REPLACE VIEW v_events AS
    SELECT event_id, meter_id, ts, event_type, severity FROM events
    """,
    """
    CREATE OR REPLACE VIEW v_meter_daily AS
    SELECT meter_id, CAST(ts AS DATE) AS read_date,
           round(sum(kwh), 3) AS kwh,
           round(avg(voltage_v), 1) AS avg_voltage_v,
           round(min(voltage_v), 1) AS min_voltage_v,
           count(*) AS intervals_received
    FROM reads GROUP BY 1, 2
    """,
    # Daily energy balance per DT: DT input meter vs sum of consumer meters.
    """
    CREATE OR REPLACE VIEW v_dt_daily AS
    WITH dtd AS (
        SELECT dt_id, CAST(ts AS DATE) AS read_date,
               sum(kwh) AS dt_kwh, max(kwh) * 2 AS peak_kw
        FROM dt_reads GROUP BY 1, 2
    ),
    cons AS (
        SELECT m.dt_id, CAST(r.ts AS DATE) AS read_date, sum(r.kwh) AS metered_kwh
        FROM reads r JOIN meters m USING (meter_id) GROUP BY 1, 2
    ),
    comm AS (
        SELECT m.dt_id, c.read_date, avg(c.intervals_received) / 48 * 100 AS avg_comm_pct
        FROM daily_comm c JOIN meters m USING (meter_id) GROUP BY 1, 2
    )
    SELECT d.dt_id, d.read_date,
           round(d.dt_kwh, 1) AS dt_kwh,
           round(c.metered_kwh, 1) AS metered_kwh,
           round(100.0 * (d.dt_kwh - c.metered_kwh) / d.dt_kwh, 2) AS loss_pct,
           round(d.peak_kw / 0.95 / t.capacity_kva * 100, 1) AS peak_loading_pct,
           round(cm.avg_comm_pct, 1) AS avg_comm_pct
    FROM dtd d
    JOIN cons c USING (dt_id, read_date)
    JOIN comm cm USING (dt_id, read_date)
    JOIN dts t USING (dt_id)
    """,
]


def create_views(con: duckdb.DuckDBPyConnection) -> None:
    for ddl in VIEW_DDL:
        con.execute(ddl)


def writable_conn(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def readonly_conn(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection with file/network access disabled (defence in depth)."""
    path = Path(path or config.DB_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate the dataset first: python -m copilot.cli generate"
        )
    return duckdb.connect(
        str(path), read_only=True, config={"enable_external_access": False}
    )
