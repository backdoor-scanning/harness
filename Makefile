# `make check` runs everything that can be checked without a GPU.
# It needs uv, a running Docker daemon and the internet (GitHub is not needed; the Hub is).
.PHONY: check lint test

check: lint test

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked pytest -q
