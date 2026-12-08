import os

from copilot import config


def test_dotenv_loads_values_but_real_env_wins(tmp_path):
    f = tmp_path / ".env"
    f.write_text('# comment\n\nTEST_KEY_A=from_file\nTEST_KEY_B="quoted value"\nTEST_KEY_C=\nTEST_KEY_D=file_loses\nnot a pair\n')
    os.environ["TEST_KEY_D"] = "real_env"
    try:
        config._load_dotenv(f)
        assert os.environ["TEST_KEY_A"] == "from_file"
        assert os.environ["TEST_KEY_B"] == "quoted value"
        assert "TEST_KEY_C" not in os.environ          # empty value ignored
        assert os.environ["TEST_KEY_D"] == "real_env"   # real environment wins
    finally:
        for k in ("TEST_KEY_A", "TEST_KEY_B", "TEST_KEY_C", "TEST_KEY_D"):
            os.environ.pop(k, None)


def test_missing_dotenv_is_fine(tmp_path):
    config._load_dotenv(tmp_path / "nope.env")
