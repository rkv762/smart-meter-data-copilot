"""Synthetic AMI / MDMS dataset for a fictional distribution utility.

Nothing here comes from a real utility, DISCOM or consumer. The generator plants
known problems (theft, comm outages, dead meters, overloaded and low-voltage DTs,
high-loss DTs) and records the ground truth in `truth_*` tables, which the eval
harness uses and the copilot can never query.

Hierarchy: circle > division > substation > feeder > distribution transformer (DT) > meter.
Interval data: 30-minute reads for DATA_DAYS days.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, db

SLOTS = 48
CIRCLES = [("North Circle", "N"), ("South Circle", "S"), ("East Circle", "E")]
CATEGORIES = ["Domestic", "Commercial", "Industrial", "Agricultural"]
CAT_P = [0.80, 0.12, 0.03, 0.05]
UTIL = {"Domestic": 0.25, "Commercial": 0.35, "Industrial": 0.55, "Agricultural": 0.30}
COMM_TYPES = ["RF", "GPRS", "4G"]
COMM_MISS = {"RF": 0.04, "GPRS": 0.015, "4G": 0.008}
STD_KVA = [16, 25, 63, 100, 160, 200, 250, 315, 400, 500]

FIRST = ["Aarav", "Vivaan", "Aditya", "Sai", "Arjun", "Ishaan", "Krishna", "Ananya",
         "Diya", "Kavya", "Meera", "Priya", "Riya", "Saanvi", "Rohan", "Neha"]
LAST = ["Sharma", "Verma", "Singh", "Kumar", "Gupta", "Yadav", "Mishra", "Patel",
        "Reddy", "Nair", "Das", "Khan", "Joshi", "Mehta", "Iyer", "Rao"]


def _profile(kind: str) -> np.ndarray:
    x = np.arange(SLOTS)

    def g(mu, s):
        return np.exp(-0.5 * ((x - mu) / s) ** 2)

    if kind == "Domestic":
        p = 0.35 + 0.9 * g(14, 3) + 1.3 * g(40, 4)
    elif kind == "Commercial":
        p = 0.15 + 1.4 * g(26, 7)
    elif kind == "Industrial":
        p = 0.85 + 0.2 * g(24, 10)
    else:  # Agricultural: pumping early morning and late evening
        p = 0.10 + 1.5 * g(8, 5) + 1.2 * g(42, 4)
    return p / p.mean()


def generate(db_path: Path | None = None, seed: int = config.SEED, verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    days = config.DATA_DAYS
    T = days * SLOTS
    start = pd.Timestamp(config.DATA_START)
    ts_index = start + pd.to_timedelta(np.arange(T) * 30, unit="m")
    dates = [(start + pd.Timedelta(days=d)).date() for d in range(days)]

    # ---- topology ---------------------------------------------------------
    dts, meters, consumers = [], [], []
    dt_n = m_n = 0
    for cname, cs in CIRCLES:
        for d in (1, 2):
            division = f"{cs}-Div{d}"
            for s in (1, 2):
                substation = f"SS-{cs}{d}{s}"
                for f in (1, 2):
                    feeder = f"FDR-{cs}{d}{s}{f}"
                    for _ in range(3):
                        dt_n += 1
                        dt_id = f"DT-{dt_n:03d}"
                        dts.append(dict(dt_id=dt_id, feeder_id=feeder, substation=substation,
                                        division=division, circle=cname, capacity_kva=0))
                        for _ in range(int(rng.integers(8, 21))):
                            m_n += 1
                            cat = str(rng.choice(CATEGORIES, p=CAT_P))
                            load = {"Domestic": rng.uniform(1, 5), "Commercial": rng.uniform(3, 15),
                                    "Industrial": rng.uniform(20, 80), "Agricultural": rng.uniform(3, 10)}[cat]
                            cid = f"C{int(rng.integers(10**7, 10**8 - 1))}{m_n:04d}"
                            meters.append(dict(
                                meter_id=f"MTR{m_n:06d}", consumer_id=cid, dt_id=dt_id,
                                consumer_category=cat, sanctioned_load_kw=round(float(load), 1),
                                phase=3 if cat != "Domestic" or load > 4 else 1,
                                comm_type=str(rng.choice(COMM_TYPES, p=[0.3, 0.4, 0.3])),
                                installed_on=(pd.Timestamp("2024-01-01")
                                              + pd.Timedelta(days=int(rng.integers(0, 900)))).date()))
                            consumers.append(dict(
                                consumer_id=cid,
                                name=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                                phone=f"90000{int(rng.integers(0, 100000)):05d}",
                                address=f"House {int(rng.integers(1, 400))}, {feeder}"))
    dts_df, meters_df, cons_df = pd.DataFrame(dts), pd.DataFrame(meters), pd.DataFrame(consumers)
    M, D = len(meters_df), len(dts_df)
    dt_pos = {d: i for i, d in enumerate(dts_df.dt_id)}
    meter_dt = meters_df.dt_id.map(dt_pos).to_numpy()
    dt_members = [np.where(meter_dt == i)[0] for i in range(D)]

    # ---- true consumption (before theft) ----------------------------------
    cat = meters_df.consumer_category.to_numpy()
    profiles = {c: _profile(c) for c in CATEGORIES}
    P = np.stack([profiles[c] for c in cat])                                  # (M, 48)
    base_kw = (meters_df.sanctioned_load_kw.to_numpy()
               * np.array([UTIL[c] for c in cat]) * rng.lognormal(0, 0.25, M))
    weather = 1 + 0.12 * np.sin(2 * np.pi * np.arange(days) / days) + rng.normal(0, 0.04, days)
    dow = np.array([pd.Timestamp(d).day_of_week for d in dates])
    daytype = np.ones((M, days))
    for i, c in enumerate(CATEGORIES):
        rows = cat == c
        if c == "Domestic":
            daytype[np.ix_(rows, dow >= 5)] = 1.10
        elif c == "Commercial":
            daytype[np.ix_(rows, dow == 5)] = 0.90
            daytype[np.ix_(rows, dow == 6)] = 0.50
        elif c == "Industrial":
            daytype[np.ix_(rows, dow == 6)] = 0.70
    kw = (base_kw[:, None, None] * P[:, None, :] * (weather[None, :, None] * daytype[:, :, None])
          * rng.lognormal(0, 0.12, (M, days, SLOTS)))
    true_kwh = (kw * 0.5).reshape(M, T).astype(np.float32)

    # ---- DT input meters, capacity, voltage -------------------------------
    tech_loss = rng.uniform(0.02, 0.05, D)
    dt_true = np.stack([true_kwh[idx].sum(0) for idx in dt_members])           # (D, T)
    high_loss = rng.choice(D, 4, replace=False)
    dt_kwh = dt_true * (1 + tech_loss[:, None])
    for i in high_loss:  # steady unmetered tapping on the DT
        dt_kwh[i] += dt_true[i].mean() * rng.uniform(0.12, 0.25)

    peak_kw = dt_kwh.max(1) * 2
    overload = rng.choice(np.argsort(peak_kw)[-12:], 4, replace=False)
    cap = np.zeros(D, dtype=int)
    for i in range(D):
        need = peak_kw[i] / 0.95
        if i in overload:
            fit = [s for s in STD_KVA if s <= need / 1.05]
            cap[i] = fit[-1] if fit else STD_KVA[0]
        else:
            fit = [s for s in STD_KVA if s >= need / 0.80]
            cap[i] = fit[0] if fit else STD_KVA[-1]
    dts_df["capacity_kva"] = cap
    load_ratio = (dt_kwh * 2) / (cap[:, None] * 0.95)                          # (D, T)

    low_v = rng.choice(D, 5, replace=False)
    base_v = rng.uniform(228, 236, D)
    sag_k = rng.uniform(4, 10, D)
    base_v[low_v] = rng.uniform(214, 222, 5)
    sag_k[low_v] = rng.uniform(20, 30, 5)
    dt_voltage = base_v[:, None] - sag_k[:, None] * load_ratio                 # (D, T)
    tail_drop = rng.uniform(0, 4, M)
    voltage = (dt_voltage[meter_dt] - tail_drop[:, None]
               + rng.normal(0, 1.2, (M, T))).astype(np.float32)

    # ---- theft: reads drop after a start day ------------------------------
    kwh = true_kwh.copy()
    cand = np.where(np.isin(cat, ["Domestic", "Commercial"]))[0]
    theft_idx = rng.choice(cand, int(0.03 * M), replace=False)
    theft_rows, events = [], []
    for m in theft_idx:
        sd = int(rng.integers(8, 21))
        kwh[m, sd * SLOTS:] *= rng.uniform(0.25, 0.5)
        theft_rows.append(dict(meter_id=meters_df.meter_id[m], theft_start_date=dates[sd]))
        if rng.random() < 0.7:
            events.append(dict(meter_id=meters_df.meter_id[m],
                               ts=ts_index[sd * SLOTS] + pd.Timedelta(minutes=int(rng.integers(0, 1440))),
                               event_type=str(rng.choice(["cover_open", "magnetic_tamper"])),
                               severity="CRITICAL"))
    others = np.setdiff1d(np.arange(M), theft_idx)
    for m in rng.choice(others, 15, replace=False):  # noisy non-theft alarms
        events.append(dict(meter_id=meters_df.meter_id[m],
                           ts=ts_index[int(rng.integers(0, T))], event_type="cover_open", severity="WARN"))

    # ---- communication gaps ------------------------------------------------
    miss_p = meters_df.comm_type.map(COMM_MISS).to_numpy()
    mask = rng.random((M, T)) > miss_p[:, None]
    outage_rows = []
    for i in rng.choice(D, 4, replace=False):
        sd = int(rng.integers(days - 10, days - 4))
        ln = int(rng.integers(2, 5))
        mask[np.ix_(dt_members[i], np.arange(sd * SLOTS, min((sd + ln) * SLOTS, T)))] = False
        outage_rows.append(dict(dt_id=dts_df.dt_id[i], start_date=dates[sd],
                                end_date=dates[min(sd + ln - 1, days - 1)]))
    dead_rows = []
    for m in rng.choice(M, 12, replace=False):
        n = int(rng.integers(6, 11))
        mask[m, (days - n) * SLOTS:] = False
        dead_rows.append(dict(meter_id=meters_df.meter_id[m], last_day_with_data=dates[days - n - 1]))

    # ---- other events ------------------------------------------------------
    for _ in range(300):
        m = int(rng.integers(0, M))
        t = int(rng.integers(0, T - 8))
        events.append(dict(meter_id=meters_df.meter_id[m], ts=ts_index[t], event_type="power_fail", severity="WARN"))
        events.append(dict(meter_id=meters_df.meter_id[m],
                           ts=ts_index[t] + pd.Timedelta(minutes=int(rng.integers(20, 180))),
                           event_type="power_restore", severity="INFO"))
    below = (voltage < 207).reshape(M, days, SLOTS)
    for m, d in zip(*np.where(below.any(2))):
        s = int(below[m, d].argmax())
        events.append(dict(meter_id=meters_df.meter_id[m], ts=ts_index[d * SLOTS + s],
                           event_type="low_voltage", severity="WARN"))
    events_df = pd.DataFrame(events).sort_values("ts").reset_index(drop=True)
    events_df.insert(0, "event_id", np.arange(1, len(events_df) + 1))

    # ---- assemble tables ---------------------------------------------------
    mi, si = np.where(mask)
    reads_df = pd.DataFrame({
        "meter_id": meters_df.meter_id.to_numpy()[mi],
        "ts": ts_index.to_numpy()[si],
        "kwh": np.round(kwh[mi, si], 3),
        "voltage_v": np.round(voltage[mi, si], 1),
    })
    got = mask.reshape(M, days, SLOTS).sum(2)
    comm_df = pd.DataFrame({
        "meter_id": np.repeat(meters_df.meter_id.to_numpy(), days),
        "read_date": np.tile(np.array(dates), M),
        "intervals_received": got.reshape(-1),
    })
    dt_reads_df = pd.DataFrame({
        "dt_id": np.repeat(dts_df.dt_id.to_numpy(), T),
        "ts": np.tile(ts_index.to_numpy(), D),
        "kwh": np.round(dt_kwh.reshape(-1), 3),
    })

    # ground truth derived from the data itself where possible
    daily_peak = (dt_kwh * 2 / (cap[:, None] * 0.95)).max(1)
    truth = {
        "truth_theft": pd.DataFrame(theft_rows),
        "truth_comm_outage_dts": pd.DataFrame(outage_rows),
        "truth_dead_meters": pd.DataFrame(dead_rows),
        "truth_overloaded_dts": pd.DataFrame(
            dict(dt_id=dts_df.dt_id[daily_peak > 1.0].to_numpy(),
                 peak_loading_pct=np.round(daily_peak[daily_peak > 1.0] * 100, 1))),
        "truth_high_loss_dts": pd.DataFrame(dict(dt_id=dts_df.dt_id[high_loss].to_numpy())),
        "truth_low_voltage_dts": pd.DataFrame(dict(dt_id=dts_df.dt_id[low_v].to_numpy())),
    }

    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = db.writable_conn(path)
    tables = {"dts": dts_df, "meters": meters_df, "consumers": cons_df,
              "reads": reads_df.sort_values(["meter_id", "ts"]), "dt_reads": dt_reads_df,
              "daily_comm": comm_df, "events": events_df, **truth,
              "meta": pd.DataFrame([("data_as_of", config.DATA_AS_OF), ("seed", str(seed)),
                                    ("synthetic", "true")], columns=["key", "value"])}
    for name, df in tables.items():
        con.register("_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
        con.unregister("_df")
    db.create_views(con)
    con.close()

    summary = {"meters": M, "dts": D, "interval_rows": len(reads_df), "events": len(events_df),
               **{k: len(v) for k, v in truth.items()}}
    if verbose:
        print(f"Wrote {path}  ({path.stat().st_size / 1e6:.1f} MB)")
        for k, v in summary.items():
            print(f"  {k}: {v:,}")
    return summary


if __name__ == "__main__":
    generate()
