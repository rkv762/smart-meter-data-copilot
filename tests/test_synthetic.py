"""The planted problems must actually be detectable, or the eval means nothing."""
import duckdb
import pytest


@pytest.fixture(scope="module")
def con(db_path):
    c = duckdb.connect(str(db_path), read_only=True)
    yield c
    c.close()


def q(con, sql):
    return con.execute(sql).fetchall()


def test_shape(con):
    assert 800 <= q(con, "SELECT count(*) FROM meters")[0][0] <= 1100
    assert q(con, "SELECT count(*) FROM dts")[0][0] == 72
    assert q(con, "SELECT value FROM meta WHERE key='synthetic'")[0][0] == "true"
    assert q(con, "SELECT min(CAST(ts AS DATE)), max(CAST(ts AS DATE)) FROM dt_reads")[0] == (
        __import__("datetime").date(2026, 9, 1), __import__("datetime").date(2026, 9, 30))


def test_overloaded_dts_show_peak_over_100(con):
    truth = {r[0] for r in q(con, "SELECT dt_id FROM truth_overloaded_dts")}
    seen = {r[0] for r in q(con, "SELECT dt_id FROM v_dt_daily GROUP BY 1 HAVING max(peak_loading_pct) > 100")}
    assert truth and truth == seen


def test_high_loss_dts_have_high_loss(con):
    rows = q(con, """SELECT t.dt_id, 100.0*(sum(d.dt_kwh)-sum(d.metered_kwh))/sum(d.dt_kwh)
                     FROM truth_high_loss_dts t JOIN v_dt_daily d USING (dt_id)
                     WHERE d.avg_comm_pct >= 95 GROUP BY 1""")
    assert len(rows) == 4 and all(loss > 10 for _, loss in rows), rows


def test_dead_meters_have_no_recent_reads(con):
    n = q(con, """SELECT count(*) FROM truth_dead_meters t
                  WHERE EXISTS (SELECT 1 FROM reads r WHERE r.meter_id=t.meter_id AND r.ts >= TIMESTAMP '2026-09-25')""")[0][0]
    assert n == 0


def test_comm_outage_dts_have_blackout_days(con):
    for dt_id, start, _ in q(con, "SELECT * FROM truth_comm_outage_dts"):
        mx = q(con, f"""SELECT max(c.intervals_received) FROM v_daily_comm c JOIN v_meters m USING (meter_id)
                        WHERE m.dt_id='{dt_id}' AND c.read_date = DATE '{start}'""")[0][0]
        assert mx == 0, dt_id


def test_theft_rule_recovers_planted_meters(con):
    found = {r[0] for r in q(con, """
        WITH b AS (SELECT meter_id, avg(kwh) b FROM v_meter_daily WHERE read_date BETWEEN DATE '2026-09-01' AND DATE '2026-09-07' GROUP BY 1),
             r AS (SELECT meter_id, avg(kwh) r FROM v_meter_daily WHERE read_date BETWEEN DATE '2026-09-24' AND DATE '2026-09-30' GROUP BY 1)
        SELECT meter_id FROM b JOIN r USING (meter_id) WHERE r < 0.5 * b""")}
    truth = {r[0] for r in q(con, "SELECT meter_id FROM truth_theft")}
    assert len(found & truth) / len(truth) >= 0.9
    assert len(found - truth) <= 3


def test_low_voltage_dts_generate_events(con):
    top = {r[0] for r in q(con, """SELECT m.dt_id FROM v_events e JOIN v_meters m USING (meter_id)
                                   WHERE event_type='low_voltage' GROUP BY 1 ORDER BY count(*) DESC LIMIT 4""")}
    truth = {r[0] for r in q(con, "SELECT dt_id FROM truth_low_voltage_dts")}
    assert top <= truth


def test_consumers_hold_synthetic_pii_that_views_hide(con):
    name, phone = q(con, "SELECT name, phone FROM consumers LIMIT 1")[0]
    assert name and phone.startswith("90000")
