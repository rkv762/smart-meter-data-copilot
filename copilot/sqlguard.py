"""Policy layer between the LLM and the database.

The model proposes SQL; nothing reaches DuckDB unless it passes every check here:
  1. exactly one statement, and it must be a SELECT (DuckDB's own parser decides)
  2. every table reference must be one of the allow-listed v_* views (no base
     tables, so no PII columns), with no other schema or catalog
  3. no table functions (read_csv, glob, ...) except range/generate_series
  4. CTE names may not shadow real tables or views
Execution adds: read-only connection, external access disabled, row cap, timeout.
"""
import datetime as dt
import decimal
import json
import threading
from dataclasses import dataclass, field

import duckdb

from . import config, db

SAFE_TABLE_FUNCTIONS = {"range", "generate_series"}
MAX_SQL_CHARS = 4000


class GuardError(Exception):
    """The query violated policy (never executed)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class SqlError(Exception):
    """The query was allowed but DuckDB rejected it (typo, wrong column...)."""


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool
    elapsed_ms: int = 0
    notes: list[str] = field(default_factory=list)


def _walk(node, tables, funcs, ctes):
    if isinstance(node, dict):
        t = node.get("type")
        if t == "BASE_TABLE":
            tables.append((node.get("catalog_name") or "", node.get("schema_name") or "",
                           (node.get("table_name") or "").lower()))
        elif t == "TABLE_FUNCTION":
            funcs.append(((node.get("function") or {}).get("function_name") or "").lower())
        cm = node.get("cte_map")
        if isinstance(cm, dict):
            for item in cm.get("map", []):
                ctes.add(str(item.get("key", "")).lower())
        for v in node.values():
            _walk(v, tables, funcs, ctes)
    elif isinstance(node, list):
        for v in node:
            _walk(v, tables, funcs, ctes)


def validate(sql: str, con: duckdb.DuckDBPyConnection) -> str:
    """Return the cleaned SQL or raise GuardError."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        raise GuardError("empty", "Empty query.")
    if len(cleaned) > MAX_SQL_CHARS:
        raise GuardError("too_long", f"Query longer than {MAX_SQL_CHARS} characters.")
    if ";" in cleaned:
        raise GuardError("multi_statement", "Only one statement is allowed (no semicolons).")

    raw = con.execute("SELECT json_serialize_sql(?)", [cleaned]).fetchone()[0]
    ast = json.loads(raw)
    if ast.get("error"):
        raise GuardError("not_select", "Only a single SELECT / WITH query is allowed. "
                         + str(ast.get("error_message", ""))[:120])
    if len(ast.get("statements", [])) != 1:
        raise GuardError("multi_statement", "Only one statement is allowed.")

    tables, funcs, ctes = [], [], set()
    _walk(ast, tables, funcs, ctes)

    bad_funcs = [f for f in funcs if f not in SAFE_TABLE_FUNCTIONS]
    if bad_funcs:
        raise GuardError("table_function", f"Table functions are not allowed: {sorted(set(bad_funcs))}.")

    real = {r[0].lower() for r in con.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()} | db.ALLOWED_VIEWS
    shadowed = ctes & real
    if shadowed:
        raise GuardError("cte_shadow", f"CTE names may not reuse table/view names: {sorted(shadowed)}.")

    for catalog, schema, name in tables:
        if name in ctes and not schema and not catalog:
            continue
        if (schema and schema.lower() != "main") or catalog:
            raise GuardError("schema", f"Schema/catalog qualifiers are not allowed ('{schema or catalog}').")
        if name not in db.ALLOWED_VIEWS:
            raise GuardError(
                "relation_not_allowed",
                f"'{name}' is not available. Query only these views: {sorted(db.ALLOWED_VIEWS)}.")
    return cleaned


def _jsonable(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return None if v != v else round(v, 4)
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat(sep=" ") if isinstance(v, dt.datetime) else v.isoformat()
    return str(v)


def run_query(sql: str, db_path=None) -> QueryResult:
    con = db.readonly_conn(db_path)
    try:
        cleaned = validate(sql, con)
        wrapped = f"SELECT * FROM ({cleaned}) AS _q LIMIT {config.MAX_ROWS + 1}"
        timer = threading.Timer(config.QUERY_TIMEOUT_S, con.interrupt)
        timer.start()
        t0 = dt.datetime.now()
        try:
            cur = con.execute(wrapped)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
        except duckdb.InterruptException:
            raise GuardError("timeout", f"Query exceeded {config.QUERY_TIMEOUT_S:.0f}s; narrow the date range or aggregate.")
        except duckdb.Error as e:
            raise SqlError(str(e).splitlines()[0][:300])
        finally:
            timer.cancel()
        truncated = len(rows) > config.MAX_ROWS
        rows = rows[: config.MAX_ROWS]
        return QueryResult(
            sql=cleaned, columns=cols, rows=[[_jsonable(c) for c in r] for r in rows],
            row_count=len(rows), truncated=truncated,
            elapsed_ms=int((dt.datetime.now() - t0).total_seconds() * 1000))
    finally:
        con.close()
