.PHONY: install test mock dry-run gate

install:
	python3 -m pip install -r requirements.txt

test:
	python3 -m pytest -q tests

mock:
	MOCK=1 bash run_all.sh

dry-run:
	bash serve.sh --tp 4 --cache on --dry-run

gate:
	python3 gate.py --baseline "$(BASELINE)" --candidate "$(CANDIDATE)"
