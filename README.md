# Query Automation Agent

[![CI](https://github.com/Pulkit12dhingra/Query_Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Pulkit12dhingra/Query_Agent/actions/workflows/ci.yml)

A Python application that turns natural-language questions into read-only SQL analytics using an LLM, schema retrieval (RAG), and a multi-step agent pipeline. It provides both a command-line interface and a FastAPI service.

## Features

- Natural-language-to-SQL generation with an Ollama-hosted language model
- Schema-aware retrieval using embeddings and a FAISS vector store
- Multi-step query planning, SQL validation, execution retries, and result aggregation
- CLI and FastAPI interfaces
- Read-only SQL policy, request guardrails, row limits, and execution timeouts
- Automated tests for API contracts, agent orchestration, RAG lifecycle, SQL execution, and adversarial inputs

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- [Ollama](https://ollama.com/) with a compatible local model (the default configuration uses `qwen2.5-coder:7b`)
- A supported database; SQLite is suitable for local evaluation

## Setup

```bash
git clone https://github.com/Pulkit12dhingra/Query_Agent.git
cd Query_Agent
uv sync
ollama pull qwen2.5-coder:7b
```

Start Ollama in a separate terminal if it is not already running:

```bash
ollama serve
```

Configure the model, Ollama endpoint, and database connection using the environment variables documented in `src/agent_pipeline/config.py` and your `.env` file. Do not commit credentials or secrets.

## Usage

### Command line

```bash
python query.py "Show all users"
python query.py "Find employees with salary greater than 60000"
```

### FastAPI

```bash
uv run python run_api.py
```

The API documentation is available at `http://127.0.0.1:8000/docs` when the server is running.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show the top 10 highest paid employees"}'
```

### Docker

If using the supplied Compose configuration, review its environment and database settings before starting the services:

```bash
docker compose up --build
```

## Project layout

- `src/agent_pipeline/agent/` - planning, SQL generation, and SQL validation
- `src/agent_pipeline/api/` - FastAPI application
- `src/agent_pipeline/db/` - database engine and guarded SQL execution
- `src/agent_pipeline/llms/` - LLM client and retry behavior
- `src/agent_pipeline/rag/` - schema/document loading and retrieval
- `tests/` - unit, integration, API, and security regression tests

## Security and limitations

The application is designed for read-only database analytics. Generated SQL is checked before execution, execution applies an outer row limit, and supported database connections request read-only mode. User-request checks and prompt-injection patterns are heuristic defenses, not a guarantee that every malicious or out-of-scope request will be detected. SQL parsing also has dialect-specific limitations.

**For any deployment containing valuable data, use a dedicated database account with SELECT-only privileges and grant access only to the required tables and columns.** Do not rely on application-side validation as the security boundary. Review [SECURITY.md](SECURITY.md) for the threat model, operational guidance, and adversarial tests.

## Tests and code quality

Install the development dependency group (included by default in `uv sync`) and run:

```bash
uv run pytest -q --cov=src --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
```

## Contributing

Create a focused branch, add or update tests for behavior changes, and run the test and lint commands above before opening a pull request.

## License

MIT
