def test_replay_module_imports_and_main_is_callable():
    import replay
    assert callable(replay.main)
