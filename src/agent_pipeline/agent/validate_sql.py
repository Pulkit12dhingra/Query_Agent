"""Conservative validation for read-only, single-statement SQL."""

import sqlparse
from sqlparse.sql import Statement


def parse_read_only_sql(sql: str) -> Statement:
    """Parse exactly one non-empty SELECT statement or raise ValueError.

    sqlparse is a tokenizer, not a full SQL parser. The database's read-only
    credentials and execution permissions remain the final security boundary.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty string")

    statements = [statement for statement in sqlparse.parse(sql) if str(statement).strip()]
    if len(statements) != 1:
        raise ValueError("Exactly one SQL statement is permitted")

    statement = statements[0]
    if statement.get_type() != "SELECT":
        raise ValueError("Only read-only SELECT statements are permitted")

    meaningful_tokens = [
        token
        for token in statement.flatten()
        if not token.is_whitespace and token.ttype not in sqlparse.tokens.Comment
    ]
    incomplete_endings = {
        "SELECT",
        "FROM",
        "WHERE",
        "JOIN",
        "ON",
        "AND",
        "OR",
        "BY",
        "HAVING",
        "AS",
        "WHEN",
        "THEN",
        "ELSE",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "SET",
        "VALUES",
        "INTO",
    }
    if not meaningful_tokens or meaningful_tokens[-1].value.upper() in incomplete_endings:
        raise ValueError("SQL statement appears incomplete")
    if len(meaningful_tokens) == 1:
        raise ValueError("SQL statement appears incomplete")

    # Reject transaction/session commands and multiple statements are already
    # excluded above. SELECT INTO is a write operation in several dialects.
    if any(
        token.value.upper() == "INTO" and token.ttype in sqlparse.tokens.Keyword
        for token in meaningful_tokens
    ):
        raise ValueError("SELECT INTO is not permitted")

    return statement


def sql_is_plausible(sql: str) -> bool:
    """Return whether SQL is a single read-only SELECT statement."""
    try:
        parse_read_only_sql(sql)
    except (TypeError, ValueError):
        return False
    return True
