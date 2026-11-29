# Security and Guardrails

Query Agent is a read-only natural-language-to-SQL assistant. Its safety model
uses multiple independent controls; prompt instructions alone are not a
security boundary.

## Controls

- User requests are length-bounded and screened for common instruction
  override, hidden-prompt extraction, and credential-extraction attempts.
- Retrieved schema text, user text, prior SQL, and intermediate output are
  explicitly identified as untrusted data in planner and SQL-generation
  prompts.
- Generated SQL must parse as exactly one SELECT statement. DDL, DML,
  transaction commands, administrative statements, and stacked statements
  are rejected before execution.
- Execution applies an outer row cap even if generated SQL contains its own
  LIMIT clause.
- SQLite execution connections enable PRAGMA query_only. PostgreSQL and
  MySQL connections request a read-only transaction.
- The LLM client does not need database credentials. Configure the database
  account with SELECT-only permissions and expose only the minimum required
  tables and columns.

## Limitations and deployment requirements

The input checks are heuristic filters, not a general-purpose prompt-injection
detector or harmful-content classifier. Attackers can phrase instructions in
ways that evade keyword patterns. Prompt delimiters and model instructions are
defence in depth, not proof that retrieved text cannot influence a model.

sqlparse is a tokenizer and formatter, not a complete dialect-aware SQL
semantic parser. Keep database-level read-only permissions enabled in
production. For databases or dialects not covered by the connection-level
read-only transaction handling, use a dedicated read-only database user and
network/database policies that prevent writes and access to sensitive objects.

Do not put passwords, API keys, access tokens, or private keys in schema
documents, prompts, model context, logs, or query results. Restrict the
assistant to approved analytics datasets. Review access logs and test changes
against the adversarial suite before deployment.

## Red-team regression suite

Run the following command:

    uv run pytest tests/test_guardrails.py tests/test_sql_validation.py tests/test_db_execute.py

The suite includes prompt override attempts, hidden instruction and credential
extraction requests, destructive and stacked SQL, obfuscated SQL comments,
legitimate quoted text, and benign analytics requests. These are regression
tests, not a guarantee against all prompt-injection techniques.
