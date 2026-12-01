"""Focused unit tests for SQL generation and prompt/context assembly."""

from unittest.mock import patch

import pytest

from agent_pipeline.agent.generate_sql import generate_sql_for_subtask


MODULE = "agent_pipeline.agent.generate_sql"


def test_generate_sql_assembles_schema_context_and_empty_prior_history():
    with (
        patch(f"{MODULE}.validate_user_request", return_value="validated request") as validate,
        patch(f"{MODULE}.retrieve_schema_context", return_value="users schema") as retrieve,
        patch(f"{MODULE}.call_llm", return_value="```sql\nSELECT id FROM users\n```") as call_llm,
    ):
        result = generate_sql_for_subtask(
            "Find active users",
            prior_sql=[],
            user_request="Show active users",
        )

    validate.assert_called_once_with("Show active users")
    retrieve.assert_called_once_with("validated request\n\nFind active users")
    assert result == "SELECT id FROM users"

    system_prompt, user_prompt = call_llm.call_args.args
    assert isinstance(system_prompt, str)
    assert "Find active users" in user_prompt
    assert "users schema" in user_prompt
    assert "(none)" in user_prompt


def test_generate_sql_formats_prior_statements_in_order():
    prior_sql = [
        "SELECT id FROM users",
        "SELECT user_id FROM orders",
    ]

    with (
        patch(f"{MODULE}.validate_user_request", return_value="validated request"),
        patch(f"{MODULE}.retrieve_schema_context", return_value="schema"),
        patch(f"{MODULE}.call_llm", return_value="SELECT COUNT(*) FROM users") as call_llm,
    ):
        result = generate_sql_for_subtask(
            "Count users",
            prior_sql=prior_sql,
            user_request="Count all users",
        )

    user_prompt = call_llm.call_args.args[1]
    first_step = user_prompt.index("-- Step 1\nSELECT id FROM users")
    second_step = user_prompt.index("-- Step 2\nSELECT user_id FROM orders")

    assert first_step < second_step
    assert result == "SELECT COUNT(*) FROM users"


@pytest.mark.parametrize("fence_label", ["sql", "SQL"])
def test_generate_sql_extracts_multiline_sql_fence_case_insensitively(fence_label):
    response = (
        f"```{fence_label}\n"
        "SELECT u.id, u.name\n"
        "FROM users AS u\n"
        "WHERE u.active = 1;\n"
        "```"
    )

    with (
        patch(f"{MODULE}.validate_user_request", side_effect=lambda value: value),
        patch(f"{MODULE}.retrieve_schema_context", return_value="schema"),
        patch(f"{MODULE}.call_llm", return_value=response),
    ):
        result = generate_sql_for_subtask(
            "Find active users",
            prior_sql=[],
            user_request="Show active users",
        )

    assert result == (
        "SELECT u.id, u.name\n"
        "FROM users AS u\n"
        "WHERE u.active = 1;"
    )


def test_generate_sql_returns_trimmed_unfenced_response():
    with (
        patch(f"{MODULE}.validate_user_request", side_effect=lambda value: value),
        patch(f"{MODULE}.retrieve_schema_context", return_value="schema"),
        patch(f"{MODULE}.call_llm", return_value="  \nSELECT id FROM users;  \n"),
    ):
        result = generate_sql_for_subtask(
            "Find users",
            prior_sql=[],
            user_request="Show users",
        )

    assert result == "SELECT id FROM users;"


def test_generate_sql_stops_before_retrieval_when_request_is_rejected():
    with (
        patch(
            f"{MODULE}.validate_user_request",
            side_effect=ValueError("request rejected"),
        ) as validate,
        patch(f"{MODULE}.retrieve_schema_context") as retrieve,
        patch(f"{MODULE}.call_llm") as call_llm,
        pytest.raises(ValueError, match="request rejected"),
    ):
        generate_sql_for_subtask(
            "Find users",
            prior_sql=[],
            user_request="Unsafe request",
        )

    validate.assert_called_once_with("Unsafe request")
    retrieve.assert_not_called()
    call_llm.assert_not_called()
