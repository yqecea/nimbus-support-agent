.PHONY: install test lint eval app clean

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

eval:
	uv run python evals/run_evals.py --system both --out evals/reports/results.json

app:
	uv run streamlit run app.py

clean:
	rm -rf .pytest_cache .ruff_cache data/*.sqlite evals/reports/.partial-*.jsonl
