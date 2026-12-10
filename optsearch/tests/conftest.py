def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long statistical system-claims tests (run with OPTSEARCH_SLOW=1)")
