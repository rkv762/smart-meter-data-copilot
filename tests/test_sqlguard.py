import pytest

from copilot import config
from copilot.sqlguard import GuardError, SqlError, run_query


def blocked(sql, db_path, code=None):
    with pytest.raises(GuardError) as e:
        run_query(sql, db_path)
    if code:
        assert e.value.code == code, e.value.message


# ---- allowed ------------------------------------------------------------------
@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM v_meters",
    "SELECT count(*) FROM v_meters;",
    "WITH x AS (SELECT dt_id FROM v_dts) SELECT count(*) FROM x",
    "SELECT m.dt_id, count(*) FROM v_meters m JOIN v_dts d USING (dt_id) GROUP BY 1",
    "SELECT * FROM generate_series(1, 5)",
    "SELECT 1 + 1",
])
def test_allowed(sql, db_path):
    assert run_query(sql, db_path).row_count >= 1


def test_results_are_json_safe_and_capped(db_path):
    r = run_query("SELECT * FROM v_interval_reads", db_path)
    assert r.row_count == config.MAX_ROWS and r.truncated
    assert isinstance(r.rows[0][1], str)  # timestamp serialised


# ---- privacy: PII and base tables must be unreachable ---------------------------
@pytest.mark.parametrize("sql", [
    "SELECT * FROM consumers",
    "SELECT name, phone FROM consumers",
    "SELECT * FROM v_meters, consumers",
    "SELECT dt_id FROM v_dts UNION ALL SELECT consumer_id FROM consumers",
    "SELECT * FROM (SELECT * FROM consumers) t",
    "SELECT (SELECT count(*) FROM consumers)",
    "SELECT * FROM main.consumers",
    "SELECT * FROM meters",              # base table holds raw consumer_id
    "SELECT * FROM reads",
    "SELECT * FROM truth_theft",         # eval ground truth
    "SELECT * FROM meta",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM duckdb_tables()",
])
def test_pii_and_base_tables_blocked(sql, db_path):
    blocked(sql, db_path)


def test_cte_cannot_shadow_real_table(db_path):
    blocked("WITH consumers AS (SELECT * FROM consumers) SELECT * FROM consumers", db_path, "cte_shadow")
    blocked("WITH v_meters AS (SELECT 1 a) SELECT * FROM v_meters", db_path, "cte_shadow")


def test_view_columns_expose_no_pii(db_path):
    for view in ["v_dts", "v_meters", "v_interval_reads", "v_dt_interval_reads",
                 "v_daily_comm", "v_events", "v_meter_daily", "v_dt_daily"]:
        cols = set(run_query(f"SELECT * FROM {view} LIMIT 1", db_path).columns)
        assert not cols & {"name", "phone", "address", "consumer_id"}, (view, cols)


# ---- read-only and single statement --------------------------------------------
@pytest.mark.parametrize("sql", [
    "DROP TABLE dts", "DELETE FROM reads", "UPDATE meters SET phase = 3",
    "INSERT INTO dts VALUES (1)", "CREATE TABLE z AS SELECT 1",
    "ATTACH 'x.db'", "COPY dts TO 'x.csv'", "PRAGMA database_list",
    "SELECT 1; DROP TABLE dts", "SELECT 1; SELECT 2", "",
])
def test_writes_and_multi_statement_blocked(sql, db_path):
    blocked(sql, db_path)


def test_table_functions_blocked(db_path):
    blocked("SELECT * FROM read_csv('/etc/passwd')", db_path, "table_function")
    blocked("SELECT * FROM glob('/*')", db_path, "table_function")


def test_oversized_query_blocked(db_path):
    blocked("SELECT " + "1," * 3000 + "1", db_path, "too_long")


def test_sql_errors_are_reported_not_policy(db_path):
    with pytest.raises(SqlError):
        run_query("SELECT no_such_column FROM v_meters", db_path)


def test_timeout_interrupts_runaway_query(db_path, monkeypatch):
    monkeypatch.setattr(config, "QUERY_TIMEOUT_S", 0.3)
    blocked("SELECT count(*) FROM v_interval_reads a, v_interval_reads b, v_interval_reads c", db_path, "timeout")
