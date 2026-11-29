def pytest_configure(config):
    config.addinivalue_line("markers", "slow: full-size paper reproduction (minutes, several GB of memory)")
