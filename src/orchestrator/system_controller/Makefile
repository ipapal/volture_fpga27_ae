PYTHON ?= python3
CAMPAIGN ?= vck190_int16_mac.toml
LIMIT ?=
PREVIEW_LIMIT = $(if $(LIMIT),$(LIMIT),1)

.PHONY: help init dry_run run resume retry_failed status report clean \
        power_init power_dry_run power_run power_status power_retry_failed power_clean

help:
	@echo "Select a campaign with make <target> CAMPAIGN=<file.toml>"
	@echo "Current campaign: $(CAMPAIGN)"
	@echo "  dry_run       Preview pending jobs without touching hardware (LIMIT=$(PREVIEW_LIMIT))"
	@echo "  init          Initialize progress if missing"
	@echo "  run, resume   Run pending jobs (use LIMIT=1 for a single job)"
	@echo "  status        Show campaign progress"
	@echo "  retry_failed  Run failed and pending jobs"
	@echo "  report        Summarize voltage ranges under state/"
	@echo "  clean         Delete only the selected campaign's progress CSV"
	@echo "Power sampling: power_dry_run, power_init, power_run, power_status, power_retry_failed, power_clean"

init status report clean power_init power_status power_clean:
	$(PYTHON) orchestrate.py $(subst _,-,$@) "$(CAMPAIGN)"

run retry_failed power_run power_retry_failed:
	$(PYTHON) orchestrate.py $(subst _,-,$@) "$(CAMPAIGN)" $(if $(LIMIT),--limit "$(LIMIT)")

resume: run

dry_run:
	$(PYTHON) orchestrate.py run "$(CAMPAIGN)" --limit "$(PREVIEW_LIMIT)" --dry-run

power_dry_run:
	$(PYTHON) orchestrate.py power-run "$(CAMPAIGN)" --limit "$(PREVIEW_LIMIT)" --dry-run
