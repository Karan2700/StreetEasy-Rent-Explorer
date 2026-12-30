PYTHON ?= python3

.PHONY: data train notebook demo test release
data:
	$(PYTHON) scripts/download_data.py
train:
	$(PYTHON) scripts/train.py
notebook:
	$(PYTHON) scripts/build_notebook.py --execute
demo:
	$(PYTHON) scripts/build_demo.py
test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -v
release: notebook demo test
	$(PYTHON) scripts/verify_release.py
	$(PYTHON) scripts/write_summary.py
	$(PYTHON) scripts/package_release.py
