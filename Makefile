# Makefile for Intelligent Document Assistant

.PHONY: help install test test-unit test-integration test-slow test-coverage clean lint format type-check setup-dev run-tests

# Default target
help:
	@echo "Available commands:"
	@echo "  install          Install dependencies"
	@echo "  setup-dev        Setup development environment"
	@echo "  test             Run all tests"
	@echo "  test-unit        Run unit tests only"
	@echo "  test-integration Run integration tests only"
	@echo "  test-slow        Run slow/performance tests"
	@echo "  test-coverage    Run tests with coverage report"
	@echo "  lint             Run linting checks"
	@echo "  format           Format code with black"
	@echo "  type-check       Run type checking with mypy"
	@echo "  clean            Clean temporary files and caches"
	@echo "  run-doc-chat     Run document chat application"
	@echo "  run-enhanced     Run enhanced chat application"
	@echo "  run-email        Run email assistant"
	@echo "  upload-docs      Launch document upload interface"

# Installation and setup
install:
	pip install -r requirements.txt

setup-dev:
	pip install -r requirements.txt
	pip install black isort mypy flake8
	@echo "Development environment setup complete!"

# Testing
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v -m "not integration and not slow"

test-integration:
	pytest tests/integration/ -v -m "integration"

test-slow:
	pytest tests/ -v -m "slow"

test-coverage:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

test-quick:
	pytest tests/unit/ -v -x --tb=short

test-ollama:
	pytest tests/ -v -m "ollama"

# Code quality
lint:
	flake8 src/ tests/ applications/ --max-line-length=100 --ignore=E203,W503
	@echo "Linting complete!"

format:
	black src/ tests/ applications/ --line-length=100
	isort src/ tests/ applications/ --profile=black
	@echo "Code formatting complete!"

type-check:
	mypy src/ --ignore-missing-imports --disable-error-code=import
	@echo "Type checking complete!"

# Cleaning
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type f -name ".coverage.*" -delete
	@echo "Cleanup complete!"

# Application runners
run-doc-chat:
	python applications/document_chat.py

run-enhanced:
	python applications/enhanced_chat.py

run-email:
	python applications/email_assistant.py

upload-docs:
	python -m src.interfaces.file_uploader

collect-emails:
	python -m src.integrations.email_collector

# Configuration and setup helpers
create-config:
	python -c "from src.utils.configuration import ConfigurationManager; cm = ConfigurationManager(); cm.create_sample_config_file()"

create-env:
	python -c "from src.utils.configuration import create_default_environment_file; create_default_environment_file()"

# Development workflow
dev-setup: setup-dev create-config create-env
	@echo "Development setup complete!"
	@echo "1. Edit .env file with your configuration"
	@echo "2. Install Ollama models: ollama pull llama3 && ollama pull qwen3-embedding"
	@echo "3. Run tests: make test-unit"
	@echo "4. Upload documents: make upload-docs"
	@echo "5. Start chatting: make run-enhanced"

# CI/CD helpers
ci-test: lint type-check test-coverage
	@echo "CI tests complete!"

pre-commit: format lint type-check test-unit
	@echo "Pre-commit checks complete!"

# Performance testing
benchmark:
	pytest tests/ -v -m "slow" --benchmark-only
	@echo "Benchmark tests complete!"

# Documentation generation (if using sphinx or similar)
docs:
	@echo "Documentation generation not yet configured"

# Docker commands (if using Docker)
docker-build:
	@echo "Docker build not yet configured"

docker-test:
	@echo "Docker testing not yet configured"

# Show project statistics
stats:
	@echo "Project Statistics:"
	@echo "==================="
	@echo "Lines of code:"
	@find src/ -name "*.py" -exec wc -l {} + | tail -1
	@echo "Test lines:"
	@find tests/ -name "*.py" -exec wc -l {} + | tail -1
	@echo "Total Python files:"
	@find . -name "*.py" | wc -l
	@echo "Test coverage:"
	@pytest tests/ --cov=src --cov-report=term | grep "TOTAL" || echo "Run 'make test-coverage' first"