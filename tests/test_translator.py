import io
import json
import threading
import urllib.error

import pytest

import translator
from translator import (RetryWithSmallerBatch, Settings, TranslationError, TranslationRateLimited,
                        completion_url, group_definitions, parse_block_translations, screenshot_batches)


# --- API address -------------------------------------------------------------------------------

@pytest.mark.parametrize(("value", "expected"), [
    ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1/chat/completions"),
    ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1/chat/completions"),
    ("https://api.example.com", "https://api.example.com/v1/chat/completions"),
    ("https://api.example.com/v1/chat/completions", "https://api.example.com/v1/chat/completions"),
    ("https://api.example.com/v4", "https://api.example.com/v4/chat/completions"),
    ("https://api.example.com/v1?key=1", "https://api.example.com/v1/chat/completions?key=1"),
])
def test_completion_url(value, expected):
    assert completion_url(value) == expected


@pytest.mark.parametrize("value", [
    "", "api.example.com", "ftp://api.example.com", "http://user@api.example.com",
    "http://api.example.com/v1#part", "http://api. example.com", "http://api.example.com:99999",
    " https://api.example.com",  # The settings form strips input before validating.
])
def test_completion_url_rejects_invalid_addresses(value):
    with pytest.raises(ValueError):
        completion_url(value)


# --- Settings ----------------------------------------------------------------------------------

def test_settings_round_trip_without_key(tmp_path):
    path = tmp_path / "settings.json"
    original = Settings(api_url="https://api.example.com/v1", model="m", target="English",
                        selection=False, selection_mode="hotkey", selection_hotkey="Mouse4",
                        screenshot_hotkey="F8")
    original.save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "api_key" not in saved and "encrypted_api_key" not in saved
    assert Settings.load(path) == original
    assert not path.with_suffix(".tmp").exists()


def test_settings_load_defaults_when_missing(tmp_path):
    assert Settings.load(tmp_path / "missing.json") == Settings()


def test_settings_load_ignores_wrong_types_and_migrates_hover(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"selection": "yes", "model": 3, "hover": "off", "unknown": 1}),
                    encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.selection is True and loaded.model == ""
    assert loaded.hover == "alt" and loaded.hover_enabled is False

    path.write_text(json.dumps({"hover": "tap", "selection_hotkey": "F8"}), encoding="utf-8")
    migrated = Settings.load(path)
    assert migrated.hover == "alt" and migrated.selection_hotkey == "Ctrl + Alt"


def test_settings_load_rejects_non_object(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        Settings.load(path)


@pytest.mark.parametrize("changes", [
    {"target": "  "},
    {"hover": "sometimes"},
    {"selection_mode": "manual"},
    {"selection_hotkey": "F8"},
    {"selection_hotkey": "Ctrl + Alt + T"},
    {"selection_hotkey": "Mouse4 + Alt"},
    {"clipboard_hotkey": "Ctrl + Alt + D"},
    {"dismiss_hotkey": "Ctrl + Shift + Y"},
    {"api_url": "https://api.example.com"},
    {"model": "m"},
    {"api_url": "https://api.example.com", "model": "m", "api_key": "密钥"},
    {"api_url": "https://api.example.com", "model": "m", "api_key": "a\nb"},
    {"hover_modifier": "Q"},
])
def test_settings_validate_rejects(changes):
    with pytest.raises(ValueError):
        Settings(**changes).validate()


def test_api_key_falls_back_to_environment(monkeypatch):
    monkeypatch.setenv("TRANSLATE_ANYWHERE_API_KEY", "env-key")
    assert translator.api_key(Settings()) == "env-key"
    assert translator.api_key(Settings(api_key="own")) == "own"


# --- Part-of-speech grouping -------------------------------------------------------------------

@pytest.mark.parametrize(("answer", "expected"), [
    ("n. 苹果\nn. 苹果公司", "n. 苹果; 苹果公司"),
    ("n. 苹果。\nN. 苹果公司", "n. 苹果。 苹果公司"),
    ("adj. 有趣的；v. 使感兴趣", "adj. 有趣的\nv. 使感兴趣"),
    ("adj. 有趣的 | n. 兴趣 | adj. 好玩的", "adj. 有趣的; 好玩的\nn. 兴趣"),
    ("这是一个句子。\n第二段。", "这是一个句子。\n第二段。"),
])
def test_group_definitions(answer, expected):
    assert group_definitions(answer) == expected


# --- Screenshot batches ------------------------------------------------------------------------

def test_parse_block_translations_accepts_plain_and_fenced_json():
    batch = {"1": "a", "2": "b"}
    assert parse_block_translations('{"1": " A ", "2": "B"}', batch) == {"1": "A", "2": "B"}
    assert parse_block_translations('```json\n{"1": "A", "2": "B"}\n```', batch) == {"1": "A", "2": "B"}


@pytest.mark.parametrize("response", [
    "not json", '["A", "B"]', '{"1": "A"}', '{"1": "A", "2": "B", "3": "C"}',
    '{"1": "A", "2": "  "}', '{"1": "A", "2": 2}', '{"1": "A", "1": "B", "2": "C"}',
])
def test_parse_block_translations_rejects_incomplete_results(response):
    with pytest.raises(RetryWithSmallerBatch):
        parse_block_translations(response, {"1": "a", "2": "b"})


def test_screenshot_batches_respect_block_and_character_limits():
    many = {str(i): "x" for i in range(20)}
    assert [len(batch) for batch in screenshot_batches(many)] == [16, 4]

    long = {"1": "a" * 500, "2": "b" * 500, "3": "c" * 300}
    assert [list(batch) for batch in screenshot_batches(long)] == [["1"], ["2", "3"]]

    oversized = {"1": "a" * 2000}
    assert list(screenshot_batches(oversized)) == [oversized]


class FakeBlockAPI:
    """Stand-in for chat_completion that answers JSON batches with upper-cased values."""

    def __init__(self, fail=lambda batch, calls: None):
        self.fail = fail
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, text, settings, instructions, *, timeout=12):
        batch = json.loads(text)
        with self.lock:
            self.calls.append(batch)
            calls = len(self.calls)
        error = self.fail(batch, calls)
        if error is not None:
            raise error
        return json.dumps({key: value.upper() for key, value in batch.items()})


def test_translate_blocks_splits_and_rejoins_long_blocks(monkeypatch, settings):
    api = FakeBlockAPI()
    monkeypatch.setattr(translator, "chat_completion", api)
    long_text = " ".join(["word"] * 400)  # About 2,000 characters.
    result = translator.translate_blocks(["first", long_text, "last"], settings)
    assert result == ["FIRST", long_text.upper(), "LAST"]
    sent_keys = [key for batch in api.calls for key in batch]
    assert "1" in sent_keys and "2.1" in sent_keys and "2.2" in sent_keys and "2" not in sent_keys


def test_translate_blocks_rejoins_split_cjk_without_extra_spaces(monkeypatch, settings):
    def chinese_api(text, _settings, _instructions, *, timeout=12):
        batch = json.loads(text)
        mapping = {"1.1": "第一部分内容，", "1.2": "第二部分内容。", "1.3": "第三部分"}
        return json.dumps({key: mapping[key] for key in batch}, ensure_ascii=False)

    monkeypatch.setattr(translator, "chat_completion", chinese_api)
    long_text = " ".join(["word"] * 400)
    result = translator.translate_blocks([long_text], settings)
    assert result == ["第一部分内容，第二部分内容。第三部分"]


def test_screenshot_batches_retry_after_rate_limit(monkeypatch, settings):
    api = FakeBlockAPI(lambda batch, calls: TranslationRateLimited("429") if calls == 1 else None)
    monkeypatch.setattr(translator, "chat_completion", api)
    batches = [{"1": "a"}, {"2": "b"}, {"3": "c"}]
    assert translator.translate_screenshot_batches(batches, settings, "", lambda: True) == {
        "1": "A", "2": "B", "3": "C"}


def test_screenshot_batches_split_when_api_asks_for_smaller_batches(monkeypatch, settings):
    api = FakeBlockAPI(lambda batch, calls: RetryWithSmallerBatch("too big") if len(batch) > 1 else None)
    monkeypatch.setattr(translator, "chat_completion", api)
    batch = {str(i): f"t{i}" for i in range(1, 5)}
    result = translator.translate_screenshot_batches([batch], settings, "", lambda: True)
    assert result == {key: value.upper() for key, value in batch.items()}
    assert max(len(call) for call in api.calls[1:]) <= 2


def test_screenshot_batches_raise_other_failures(monkeypatch, settings):
    api = FakeBlockAPI(lambda batch, calls: TranslationError("bad key"))
    monkeypatch.setattr(translator, "chat_completion", api)
    with pytest.raises(TranslationError, match="bad key"):
        translator.translate_screenshot_batches([{"1": "a"}], settings, "", lambda: True)


def test_screenshot_batches_return_none_when_cancelled(monkeypatch, settings):
    api = FakeBlockAPI()
    monkeypatch.setattr(translator, "chat_completion", api)
    assert translator.translate_screenshot_batches([{"1": "a"}], settings, "", lambda: False) is None
    assert api.calls == []


def test_screenshot_batches_return_promptly_when_cancelled_mid_flight(monkeypatch, settings):
    started = threading.Event()
    release = threading.Event()
    active = True

    def blocking_api(text, settings, instructions, *, timeout=12):
        started.set()
        release.wait(5)
        batch = json.loads(text)
        return json.dumps({key: value.upper() for key, value in batch.items()})

    monkeypatch.setattr(translator, "chat_completion", blocking_api)
    result = []
    worker = threading.Thread(
        target=lambda: result.append(
            translator.translate_screenshot_batches([{"1": "a"}, {"2": "b"}], settings, "", lambda: active)
        ),
        daemon=True,
    )
    try:
        worker.start()
        assert started.wait(1)
        active = False
        worker.join(timeout=0.5)
        assert not worker.is_alive()
        assert result == [None]
    finally:
        release.set()
        worker.join(timeout=1)


def test_screenshot_batches_fail_promptly_without_waiting_for_other_batch(monkeypatch, settings):
    slow_started = threading.Event()
    release = threading.Event()

    def mixed_api(text, settings, instructions, *, timeout=12):
        batch = json.loads(text)
        if "1" in batch:
            slow_started.set()
            release.wait(5)
            return json.dumps({"1": "A"})
        slow_started.wait(1)
        raise TranslationError("bad key")

    monkeypatch.setattr(translator, "chat_completion", mixed_api)
    errors = []

    def run():
        try:
            translator.translate_screenshot_batches([{"1": "a"}, {"2": "b"}], settings, "", lambda: True)
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        worker.join(timeout=1.5)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], TranslationError) and "bad key" in str(errors[0])
    finally:
        release.set()
        worker.join(timeout=1)


# --- Text translation --------------------------------------------------------------------------

class FakeTextAPI:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, text, settings, instructions, *, timeout=12):
        self.calls.append((text, instructions))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_translate_requires_configuration_and_length():
    with pytest.raises(TranslationError):
        translator.translate("hello", Settings())
    configured = Settings(api_url="http://localhost/v1", model="m")
    for text in ("", "   ", "x" * (translator.TEXT_LIMIT + 1)):
        with pytest.raises(TranslationError):
            translator.translate(text, configured)


def test_translate_chooses_direction_for_selection(monkeypatch, settings):
    api = FakeTextAPI("translation")
    monkeypatch.setattr(translator, "chat_completion", api)
    translator.translate("hello", settings)
    translator.translate("hello world", settings, auto_zh_en=True)
    translator.translate("你好，世界", settings, auto_zh_en=True)
    plain, mixed, chinese = (instructions for _, instructions in api.calls)
    assert f"into {settings.target}" in plain
    assert "Simplified Chinese" in mixed
    assert chinese.startswith("Translate the user's Chinese text into English.")


def test_translate_retries_when_english_answer_contains_chinese(monkeypatch, settings):
    api = FakeTextAPI("你好 world", "hello world")
    monkeypatch.setattr(translator, "chat_completion", api)
    assert translator.translate("你好世界", settings, auto_zh_en=True) == "hello world"
    assert "Do not include any Chinese characters" in api.calls[1][1]

    translator.translation_cache.clear()
    monkeypatch.setattr(translator, "chat_completion", FakeTextAPI("还是中文"))
    with pytest.raises(TranslationError):
        translator.translate("你好世界", settings, auto_zh_en=True)


def test_translate_groups_part_of_speech_when_annotating(monkeypatch, settings):
    monkeypatch.setattr(translator, "chat_completion", FakeTextAPI("n. 苹果\nn. 苹果公司"))
    assert translator.translate("apple", settings, annotate_pos=True) == "n. 苹果; 苹果公司"


def test_translation_cache_reuses_answers_for_same_configuration(monkeypatch, settings):
    api = FakeTextAPI("你好")
    monkeypatch.setattr(translator, "chat_completion", api)
    translator.translate("hello", settings)
    translator.translate("hello", settings)
    assert len(api.calls) == 1

    translator.translate("hello", Settings(api_url=settings.api_url, model="other"))
    translator.translate("hello", Settings(api_url=settings.api_url, model=settings.model, api_key="k"))
    translator.translate("hello", settings, use_cache=False)
    assert len(api.calls) == 4


def test_translation_cache_is_bounded(monkeypatch, settings):
    monkeypatch.setattr(translator, "chat_completion", FakeTextAPI("ok"))
    monkeypatch.setattr(translator, "TRANSLATION_CACHE_ENTRIES", 3)
    for index in range(5):
        translator.translate(f"text {index}", settings)
    assert len(translator.translation_cache) == 3
    assert [key[4] for key in translator.translation_cache] == ["text 2", "text 3", "text 4"]


# --- HTTP transport ----------------------------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FakeOpener:
    def __init__(self, outcome):
        self.outcome = outcome
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return FakeResponse(json.dumps(self.outcome).encode())


@pytest.fixture
def opener(monkeypatch):
    def install(outcome):
        fake = FakeOpener(outcome)
        monkeypatch.setattr(translator.urllib.request, "build_opener", lambda *handlers: fake)
        return fake
    return install


def completion(content, finish_reason="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def test_chat_completion_sends_openai_request(opener):
    fake = opener(completion("  你好  "))
    settings = Settings(api_url="https://api.example.com/v1", model="m", api_key="secret")
    assert translator.chat_completion("hello", settings, "system prompt", timeout=5) == "你好"

    request, timeout = fake.requests[0]
    payload = json.loads(request.data)
    assert request.full_url == "https://api.example.com/v1/chat/completions"
    assert request.get_method() == "POST" and timeout == 5
    assert request.get_header("Authorization") == "Bearer secret"
    assert payload["model"] == "m" and payload["stream"] is False
    assert payload["messages"] == [{"role": "system", "content": "system prompt"},
                                   {"role": "user", "content": "hello"}]
    assert "thinking" not in payload


def test_chat_completion_omits_authorization_without_key(opener):
    fake = opener(completion("ok"))
    translator.chat_completion("hello", Settings(api_url="http://localhost/v1", model="m"), "")
    assert fake.requests[0][0].get_header("Authorization") is None


def test_chat_completion_disables_deepseek_thinking(opener):
    fake = opener(completion("ok"))
    translator.chat_completion("hello", Settings(api_url="https://api.deepseek.com", model="m"), "")
    assert json.loads(fake.requests[0][0].data)["thinking"] == {"type": "disabled"}


def http_error(code):
    return urllib.error.HTTPError("https://api.example.com", code, "error", {}, None)


@pytest.mark.parametrize(("outcome", "error", "message"), [
    (http_error(401), TranslationError, "密钥"),
    (http_error(404), TranslationError, "地址和模型"),
    (http_error(302), TranslationError, "HTTP 302"),
    (http_error(429), TranslationRateLimited, "429"),
    (http_error(413), RetryWithSmallerBatch, "大小限制"),
    (http_error(504), RetryWithSmallerBatch, "超时"),
    (urllib.error.URLError(TimeoutError()), RetryWithSmallerBatch, "超时"),
    (TimeoutError(), RetryWithSmallerBatch, "超时"),
    (ConnectionResetError(), RetryWithSmallerBatch, "中断"),
    (urllib.error.URLError(ConnectionRefusedError()), TranslationError, "无法连接"),
    ({"unexpected": True}, TranslationError, "Chat Completions"),
    (completion("cut off", "length"), RetryWithSmallerBatch, "长度上限"),
    (completion("   "), TranslationError, "未返回译文"),
    (completion(None), TranslationError, "未返回译文"),
])
def test_chat_completion_maps_failures(opener, settings, outcome, error, message):
    opener(outcome)
    with pytest.raises(error, match=message) as raised:
        translator.chat_completion("hello", settings, "")
    assert type(raised.value) is error


def test_redirects_are_not_followed():
    assert translator.RejectRedirects().redirect_request() is None


# --- Offline dictionary integration & fallback -------------------------------------------------

@pytest.fixture
def sample_dict_db(tmp_path):
    import sqlite3
    import dictionary as dict_mod

    path = tmp_path / "stardict.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(dict_mod.CREATE_SCHEMA)
        conn.executemany(
            "INSERT INTO stardict (word, phonetic, definition, translation, exchange) VALUES (?, ?, ?, ?, ?)",
            [
                ("apple", "'æpl", "fruit", "n. 苹果\nn. 苹果公司", ""),
                ("run", "rʌn", "move", "v. 跑", ""),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return path


def test_hover_uses_offline_dict_without_api(monkeypatch, sample_dict_db):
    api = FakeTextAPI("不应调用")
    monkeypatch.setattr(translator, "chat_completion", api)
    # Works completely offline without API configuration.
    offline_only = Settings(offline_dict=True, offline_dict_path=str(sample_dict_db))
    result = translator.translate("apple", offline_only, annotate_pos=True, prefer_offline_dict=True)
    assert result == "/'æpl/\nn. 苹果; 苹果公司"
    assert api.calls == []

    # Also prefers offline dictionary even when API is configured.
    with_api = Settings(api_url="http://127.0.0.1:11434/v1", model="m",
                        offline_dict=True, offline_dict_path=str(sample_dict_db))
    assert translator.translate("run", with_api, annotate_pos=True, prefer_offline_dict=True) == "/rʌn/\nv. 跑"
    assert api.calls == []


def test_hover_falls_back_to_api_on_miss_or_non_chinese_target(monkeypatch, sample_dict_db):
    api = FakeTextAPI("n. 未知词")
    monkeypatch.setattr(translator, "chat_completion", api)
    with_api = Settings(api_url="http://127.0.0.1:11434/v1", model="m",
                        offline_dict=True, offline_dict_path=str(sample_dict_db))
    assert translator.translate("unknownword", with_api, annotate_pos=True, prefer_offline_dict=True) == "n. 未知词"
    assert len(api.calls) == 1

    # Non-Chinese target falls back to API instead of returning Chinese.
    jp = Settings(api_url="http://127.0.0.1:11434/v1", model="m", target="日本語",
                  offline_dict=True, offline_dict_path=str(sample_dict_db))
    assert translator.translate("apple", jp, annotate_pos=True, prefer_offline_dict=True) == "n. 未知词"
    assert len(api.calls) == 2


def test_hover_without_api_reports_miss_and_missing_dict(sample_dict_db, tmp_path):
    offline_only = Settings(offline_dict=True, offline_dict_path=str(sample_dict_db))
    with pytest.raises(TranslationError, match="未收录"):
        translator.translate("unknownword", offline_only, prefer_offline_dict=True)

    non_zh = Settings(target="日本語", offline_dict=True, offline_dict_path=str(sample_dict_db))
    with pytest.raises(TranslationError, match="仅支持英译中"):
        translator.translate("apple", non_zh, prefer_offline_dict=True)

    missing = Settings(offline_dict=True, offline_dict_path=str(tmp_path / "none.db"))
    with pytest.raises(TranslationError, match="下载或导入离线词典"):
        translator.translate("apple", missing, prefer_offline_dict=True)


def test_non_hover_and_disabled_offline_dict_use_api(monkeypatch, sample_dict_db):
    api = FakeTextAPI("API 译文")
    monkeypatch.setattr(translator, "chat_completion", api)
    with_api = Settings(api_url="http://127.0.0.1:11434/v1", model="m",
                        offline_dict=True, offline_dict_path=str(sample_dict_db))
    # Selection / clipboard does not set prefer_offline_dict.
    assert translator.translate("apple", with_api, prefer_offline_dict=False) == "API 译文"
    # Disabled offline_dict skips dictionary even for hover.
    disabled = Settings(api_url="http://127.0.0.1:11434/v1", model="m",
                        offline_dict=False, offline_dict_path=str(sample_dict_db))
    assert translator.translate("run", disabled, prefer_offline_dict=True) == "API 译文"
    assert len(api.calls) == 2


def test_selection_reuses_offline_dict_for_english_words_and_falls_back(monkeypatch, sample_dict_db):
    api = FakeTextAPI("API translation")
    monkeypatch.setattr(translator, "chat_completion", api)
    # Selection mode translates English to Chinese even when target is non-Chinese.
    with_api = Settings(api_url="http://127.0.0.1:11434/v1", model="m", target="English",
                        offline_dict=True, offline_dict_path=str(sample_dict_db))
    assert translator.translate('"apple."', with_api, annotate_pos=True,
                                auto_zh_en=True, prefer_offline_dict=True) == "/'æpl/\nn. 苹果; 苹果公司"
    assert api.calls == []

    # Chinese selections and English sentences fall back to API.
    assert translator.translate("苹果", with_api, annotate_pos=True,
                                auto_zh_en=True, prefer_offline_dict=True) == "API translation"
    assert translator.translate("This is a full sentence.", with_api, annotate_pos=True,
                                auto_zh_en=True, prefer_offline_dict=True) == "API translation"
    assert len(api.calls) == 2

    # Without API, unrecorded selection reports a clear message.
    offline_only = Settings(offline_dict=True, offline_dict_path=str(sample_dict_db))
    with pytest.raises(TranslationError, match="未收录该内容"):
        translator.translate("This is a full sentence.", offline_only,
                             auto_zh_en=True, prefer_offline_dict=True)


def test_settings_validate_rejects_invalid_offline_dict_path():
    with pytest.raises(ValueError, match="离线词典路径"):
        Settings(offline_dict_path="bad\npath.db").validate()
