PY := PYTHONPATH=$(CURDIR) python3

.PHONY: dashboard b1 b2 checks
dashboard:
	$(PY) results/dashboard.py
b1:
	$(PY) results/scripts/b1_s20.py 200
b2:
	$(PY) results/scripts/b2_team.py 24
checks:
	$(PY) results/scripts/world_checks.py
