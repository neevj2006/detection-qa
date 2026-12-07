PYTHON ?= python
DEVICE ?= cpu
EPOCHS ?= 12

.PHONY: data train detect qa serve drift test boston

data:
	"$(PYTHON)" -m src.data_prep

train:
	"$(PYTHON)" -m src.train --device $(DEVICE) --epochs $(EPOCHS)

detect:
	"$(PYTHON)" -m src.detect --device $(DEVICE)

qa:
	"$(PYTHON)" -m src.qa_rules

serve:
	"$(PYTHON)" -m uvicorn src.api:app --host 127.0.0.1 --port 8000

drift:
	"$(PYTHON)" -m src.drift

test:
	"$(PYTHON)" -m pytest -q

boston:
	"$(PYTHON)" -m data.boston311
