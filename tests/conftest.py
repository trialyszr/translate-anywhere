import pytest

import dictionary
import translator


@pytest.fixture(autouse=True)
def isolated_translator(monkeypatch):
    """Keep module-level state from leaking between tests."""
    monkeypatch.delenv("TRANSLATE_ANYWHERE_API_KEY", raising=False)
    translator.translation_cache.clear()
    yield
    translator.translation_cache.clear()
    dictionary.default_dictionary.close()


@pytest.fixture
def settings():
    return translator.Settings(api_url="http://127.0.0.1:11434/v1", model="test-model")
