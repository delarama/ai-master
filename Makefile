# Common dev commands. Run `make check` before pushing; CI runs the same steps.
.PHONY: install lint typecheck test check push

install:
	pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy

test:
	pytest -q

check: lint typecheck test

# Push only if every check passes. Make stops at the first failing prerequisite,
# unlike `make check; git push`, which pushes whatever happened.
push: check
	git push -u origin HEAD
