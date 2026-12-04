# Common dev commands. Run `make check` before pushing; CI runs the same steps.
.PHONY: install lint typecheck test check

install:
	pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .

typecheck:
	mypy

test:
	pytest -q

check: lint typecheck test
