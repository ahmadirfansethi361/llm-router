.PHONY: install test lint bench run docker

install:
	pip install -e ".[dev,api]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

bench:
	python bench/run_bench.py

run:
	uvicorn llm_router.api:app --reload

docker:
	docker build -t llm-router . && docker run -p 8000:8000 llm-router
