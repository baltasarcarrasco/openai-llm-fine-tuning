# Makefile for development tasks

.PHONY: help install test lint format clean docker run-api

help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make lint          - Run linters"
	@echo "  make format        - Format code with black and isort"
	@echo "  make clean         - Clean temporary files"
	@echo "  make docker        - Build Docker image"
	@echo "  make run-api       - Run API server locally"
	@echo "  make notebooks     - Start Jupyter Lab"

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"
	pre-commit install

test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-fast:
	pytest tests/ -v -x

lint:
	flake8 src tests --max-line-length=100 --extend-ignore=E203,W503
	mypy src --ignore-missing-imports

format:
	black src tests --line-length=100
	isort src tests --profile=black --line-length=100

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache htmlcov .coverage
	rm -rf build dist

docker:
	docker build -f docker/Dockerfile -t openai-finetuned-api:latest .

docker-compose-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-compose-down:
	docker-compose -f docker/docker-compose.yml down

run-api:
	python -m src.deployment.api

notebooks:
	jupyter lab notebooks/

validate-data:
	@python -c "from src.data.validators import DataValidator; \
	validator = DataValidator(); \
	validator.print_validation_report('data/examples/customer_support.jsonl')"

check-all: lint test
	@echo "✅ All checks passed!"
