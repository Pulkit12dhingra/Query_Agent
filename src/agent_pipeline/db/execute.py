# execute_sql_with_limit()/timeouts -> DataFrame

"""SQL execution utilities with timeout protection and row limits."""

from contextlib import contextmanager
import signal

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from ..agent.validate_sql import parse_read_only_sql
from ..config import MAX_SQL_ROWS, SQL_TIMEOUT
from .engine import get_engine


@contextmanager
def sql_timeout(duration: int):
    """Context manager to timeout SQL operations"""

    def timeout_handler(signum, frame):
        raise TimeoutError(f"SQL execution timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    try:
        yield
    finally:
        signal.alarm(0)


def execute_sql(
    engine: Engine = None, sql: str = None, max_rows: int = None, timeout_seconds: int = None
) -> pd.DataFrame:
    """
    Execute SQL directly with timeout protection; return DataFrame. Limits rows to avoid runaway results.
    Any errors will be raised as exceptions.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("sql must be a non-empty string")
    if engine is None:
        engine = get_engine()
    if max_rows is None:
        max_rows = MAX_SQL_ROWS
    if timeout_seconds is None:
        timeout_seconds = SQL_TIMEOUT

    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
        raise ValueError("timeout_seconds must be a positive integer")

    clean_sql = sql.strip().rstrip(";").strip()
    parse_read_only_sql(clean_sql)

    # Always apply an outer cap so a model-provided LIMIT cannot bypass policy.
    limited_sql = f"SELECT * FROM ({clean_sql}) AS limited_query LIMIT {max_rows}"  # noqa: S608

    # Enforce database-level read-only mode where supported. Production
    # credentials should also be restricted to SELECT-only permissions.
    with sql_timeout(timeout_seconds), engine.connect() as conn:
        if engine.dialect.name == "sqlite":
            conn.exec_driver_sql("PRAGMA query_only = ON")
        elif engine.dialect.name in {"postgresql", "mysql"}:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        result = conn.execute(text(limited_sql))
        rows = result.fetchall()
        df = pd.DataFrame(rows, columns=result.keys())
    return df
