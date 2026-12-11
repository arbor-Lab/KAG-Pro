.PHONY: install install-dev test lint format check pre-commit clean run-notebook benchmark

# 优先使用项目虚拟环境；不存在时回退到系统 python（CI 场景）
PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python)

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

install-all:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest tests/ -v

test-cov:
	$(PYTHON) -m pytest tests/ -v --cov=src/kag_pro --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src/ tests/

format:
	$(PYTHON) -m ruff check --fix src/ tests/
	$(PYTHON) -m ruff format src/ tests/

pre-commit:
	pre-commit run --all-files

check: lint test

# 回归基准测试（需 OPENAI_API_KEY；输出 data/benchmark_results.json）
benchmark:
	$(PYTHON) -m pytest tests/ -q
	$(PYTHON) benchmarks/run_benchmark.py --dataset benchmarks/datasets/k12_test_questions.json --output data/benchmark_results.json

clean:
	rm -rf data/chroma_db/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

run-prototype:
	$(PYTHON) -c "from kag_pro.core.pipeline import RAGPipeline; \
	pipeline = RAGPipeline(); \
	pipeline.index_documents('src/kag_pro/data/textbooks'); \
	questions = ['什么是分数？', '1/2 和 1/3 哪个更大？为什么？', '三角形的内角和是多少度？']; \
	[print(f'Q: {q}\nA: {pipeline.query(q)[\"answer\"]}\n---') for q in questions]"
