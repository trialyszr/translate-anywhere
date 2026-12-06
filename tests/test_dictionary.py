import io
import os
import sqlite3
import urllib.error
import zipfile

import pytest

import dictionary as dict_mod
from dictionary import (DictionaryError, OfflineDictionary, build_sqlite_from_csv,
                        dictionary_ready, dictionary_summary, download_ecdict,
                        extract_dictionary_zip, format_entry, import_dictionary,
                        is_english_query, normalize_translation, stem_candidates,
                        supports_target, validate_database)


def make_ecdict_db(path, rows):
    conn = sqlite3.connect(path)
    try:
        conn.executescript(dict_mod.CREATE_SCHEMA)
        conn.executemany(
            "INSERT INTO stardict (word, phonetic, definition, translation, exchange) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return path


SAMPLE_ROWS = [
    ("apple", "'æpl", "a round fruit", r"n. 苹果\nn. 家伙", "s:apples"),
    ("run", "rʌn", "move fast", "v. 跑, 奔跑\nn. 奔跑", "p:ran/d:ran/i:running/3:runs"),
    ("study", "'stʌdi", "learn", "v. 学习\nn. 研究", "d:studied/p:studied/i:studying/3:studies"),
    ("studied", "", "", "", "0:study/1:dp"),
    ("interesting", "'intristiŋ", "engaging", r"a.有趣的\nad.有趣地", ""),
    ("stop", "stɒp", "halt", "v. 停止", ""),
    ("leaf", "li:f", "part of plant", "n. 叶子", ""),
    ("make", "meik", "create", "v. 制造", ""),
    ("happy", "'hæpi", "glad", "adj. 快乐的", ""),
]


# --- Formatting & query helpers ----------------------------------------------------------------

@pytest.mark.parametrize(("raw", "expected"), [
    (r"n. 苹果\nn. 家伙", "n. 苹果\nn. 家伙"),
    ("a. 有趣的\nad. 很快地\nint. 哎呀", "adj. 有趣的\nadv. 很快地\ninterj. 哎呀"),
    ("a.有趣的\nn.苹果", "adj. 有趣的\nn. 苹果"),
    ("a.m. 上午\nv.s. 对比", "a.m. 上午\nv.s. 对比"),
    ("  \n  n. 苹果  \n\n", "n. 苹果"),
])
def test_normalize_translation(raw, expected):
    assert normalize_translation(raw) == expected


def test_format_entry_handles_phonetic_and_lemma():
    assert format_entry("apple", "apple", "'æpl", "n. 苹果") == "/'æpl/\nn. 苹果"
    assert format_entry("apple", "apple", "/'æpl/", "n. 苹果") == "/'æpl/\nn. 苹果"
    assert format_entry("apples", "apple", "'æpl", "n. 苹果") == "apple  /'æpl/\nn. 苹果"
    assert format_entry("apples", "apple", "", "n. 苹果") == "apple\nn. 苹果"
    assert format_entry("apple", "apple", "'æpl", "   ") == ""


@pytest.mark.parametrize(("word", "expected"), [
    ("apples", "apple"),
    ("apple's", "apple"),
    ("studies", "study"),
    ("leaves", "leaf"),
    ("stopped", "stop"),
    ("running", "run"),
    ("making", "make"),
    ("dying", "die"),
    ("happiest", "happy"),
    ("bigger", "big"),
])
def test_stem_candidates_include_base_forms(word, expected):
    assert expected in stem_candidates(word)


@pytest.mark.parametrize(("target", "expected"), [
    ("简体中文", True), ("繁體中文", True), ("中文", True), ("Chinese", True), ("zh-CN", True),
    ("English", False), ("日本語", False), ("French", False), ("", False),
])
def test_supports_target(target, expected):
    assert supports_target(target) is expected


def test_default_dict_path_is_in_project_directory(monkeypatch, tmp_path):
    expected = dict_mod.Path(dict_mod.__file__).resolve().parent / "Localdict" / "stardict.db"
    assert dict_mod.DEFAULT_DICT_PATH == expected

    fake_exe = tmp_path / "Translate Anywhere" / "Translate Anywhere.exe"
    monkeypatch.setattr(dict_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(dict_mod.sys, "executable", str(fake_exe))
    assert dict_mod.default_dict_dir() == fake_exe.resolve().parent / "Localdict"


@pytest.mark.parametrize(("text", "expected"), [
    ("apple", True), ("self-driving", True), ("don't", True), ("hello world", True),
    ("苹果", False), ("", False), ("12345", False), ("x" * 81, False),
])
def test_is_english_query(text, expected):
    assert is_english_query(text) is expected


# --- SQLite lookup -----------------------------------------------------------------------------

def test_offline_dictionary_lookup_and_inflections(tmp_path):
    db = make_ecdict_db(tmp_path / "my dict #1.db", SAMPLE_ROWS)
    reader = OfflineDictionary()
    try:
        assert reader.lookup("Apple", str(db)) == "/'æpl/\nn. 苹果\nn. 家伙"
        assert reader.lookup("interesting", str(db)) == "/'intristiŋ/\nadj. 有趣的\nadv. 有趣地"
        # Follows exchange 0:<lemma> when the inflected row has no translation of its own.
        assert reader.lookup("studied", str(db)) == "study  /'stʌdi/\nv. 学习\nn. 研究"
        # Uses morphological stemming when the inflected form is absent from the database.
        assert reader.lookup("apples", str(db)) == "apple  /'æpl/\nn. 苹果\nn. 家伙"
        assert reader.lookup("apple's", str(db)) == "apple  /'æpl/\nn. 苹果\nn. 家伙"
        assert reader.lookup("running", str(db)) == "run  /rʌn/\nv. 跑, 奔跑\nn. 奔跑"
        assert reader.lookup("stopped", str(db)) == "stop  /stɒp/\nv. 停止"
        assert reader.lookup("leaves", str(db)) == "leaf  /li:f/\nn. 叶子"
        assert reader.lookup("making", str(db)) == "make  /meik/\nv. 制造"
        assert reader.lookup("happiest", str(db)) == "happy  /'hæpi/\nadj. 快乐的"
        # Tolerates surrounding quotes/brackets and trailing punctuation from selections.
        assert reader.lookup('"apple,"', str(db)) == "/'æpl/\nn. 苹果\nn. 家伙"
        assert reader.lookup("(running.)", str(db)) == "run  /rʌn/\nv. 跑, 奔跑\nn. 奔跑"
        assert reader.lookup("apple\nrun", str(db)) is None
        assert reader.lookup("nonexistentword", str(db)) is None
        assert reader.lookup("苹果", str(db)) is None
    finally:
        reader.close()


def test_offline_dictionary_reloads_when_file_changes(tmp_path):
    db = make_ecdict_db(tmp_path / "stardict.db", [("alpha", "", "", "n. 阿尔法", "")])
    reader = OfflineDictionary()
    try:
        assert reader.lookup("alpha", str(db)) == "n. 阿尔法"
        assert reader.lookup("beta", str(db)) is None

        conn = sqlite3.connect(db)
        try:
            conn.execute(
                "INSERT INTO stardict (word, phonetic, definition, translation, exchange) "
                "VALUES (?, ?, ?, ?, ?)",
                ("beta", "bi:tə", "", "n. 贝塔", ""),
            )
            conn.commit()
        finally:
            conn.close()
        stat = db.stat()
        os.utime(db, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        assert reader.lookup("beta", str(db)) == "/bi:tə/\nn. 贝塔"
    finally:
        reader.close()


def test_offline_dictionary_handles_missing_or_invalid_db(tmp_path):
    reader = OfflineDictionary()
    assert reader.lookup("apple", str(tmp_path / "missing.db")) is None
    bad = tmp_path / "bad.db"
    bad.write_text("not a sqlite file", encoding="utf-8")
    assert reader.lookup("apple", str(bad)) is None
    assert not dictionary_ready(str(bad))
    ready, count, path = dictionary_summary(str(bad))
    assert ready is False and count == 0 and path == bad


# --- CSV / ZIP / Import / Download -------------------------------------------------------------

def test_build_sqlite_from_csv(tmp_path):
    csv_file = tmp_path / "ecdict.csv"
    csv_file.write_text(
        "\ufeffword,phonetic,definition,translation,pos,exchange\n"
        'apple,"\'æpl",fruit,"n. 苹果\\nn. 家伙",n:100,s:apples\n'
        'apple,"\'æpl",duplicate,"n. 重复",n:100,\n'
        'run,rʌn,move,"v. 跑",v:100,\n',
        encoding="utf-8",
    )
    target = tmp_path / "out" / "stardict.db"
    db_path, count = build_sqlite_from_csv(csv_file, target)
    assert db_path == target and count == 2
    assert validate_database(target) == 2

    reader = OfflineDictionary()
    try:
        assert reader.lookup("apple", str(target)) == "/'æpl/\nn. 苹果\nn. 家伙"
        assert reader.lookup("run", str(target)) == "/rʌn/\nv. 跑"
    finally:
        reader.close()


def test_build_sqlite_from_csv_rejects_bad_headers(tmp_path):
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(DictionaryError, match="word"):
        build_sqlite_from_csv(csv_file, tmp_path / "stardict.db")


def test_import_dictionary_supports_db_csv_and_zip(tmp_path):
    default_dst = tmp_path / "app" / "stardict.db"

    # 1. Importing an external .db references it directly.
    external_db = make_ecdict_db(tmp_path / "external.db", SAMPLE_ROWS[:2])
    path, count, custom = import_dictionary(external_db, destination=default_dst)
    assert path == external_db.resolve() and count == 2 and custom == str(external_db.resolve())

    # 2. Importing a .zip containing a .db installs to default_dst and clears custom path.
    db_zip = tmp_path / "ecdict-db.zip"
    with zipfile.ZipFile(db_zip, "w") as archive:
        archive.write(external_db, arcname="stardict.db")
    path, count, custom = import_dictionary(db_zip, destination=default_dst)
    assert path == default_dst and count == 2 and custom == ""
    assert validate_database(default_dst) == 2

    # 3. Importing a .zip containing a .csv builds SQLite into default_dst.
    csv_zip = tmp_path / "ecdict-csv.zip"
    with zipfile.ZipFile(csv_zip, "w") as archive:
        archive.writestr("ecdict.csv", "word,phonetic,translation\nhello,hə'ləu,int. 你好\n")
    path, count, custom = import_dictionary(csv_zip, destination=default_dst)
    assert path == default_dst and count == 1 and custom == ""

    # 4. Importing unsupported extension fails cleanly.
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")
    with pytest.raises(DictionaryError, match="仅支持"):
        import_dictionary(txt, destination=default_dst)


def test_extract_dictionary_zip_rejects_empty_archive(tmp_path):
    archive_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("readme.txt", "nothing here")
    with pytest.raises(DictionaryError, match="未找到"):
        extract_dictionary_zip(archive_path, tmp_path / "stardict.db")


class FakeDownloadResponse(io.BytesIO):
    def __init__(self, payload):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def test_download_ecdict_installs_zip_and_reports_progress(monkeypatch, tmp_path):
    source_db = make_ecdict_db(tmp_path / "src.db", SAMPLE_ROWS[:3])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.write(source_db, arcname="stardict.db")
    zip_bytes = buf.getvalue()

    monkeypatch.setattr(dict_mod.urllib.request, "urlopen",
                        lambda req, timeout=60: FakeDownloadResponse(zip_bytes))
    messages = []
    target = tmp_path / "installed" / "stardict.db"
    db_path, count = download_ecdict(destination=target, progress=messages.append)
    assert db_path == target and count == 3
    assert any("正在下载" in msg for msg in messages)
    assert validate_database(target) == 3


def test_download_ecdict_handles_http_and_url_errors(monkeypatch, tmp_path):
    with pytest.raises(DictionaryError, match="下载地址无效"):
        download_ecdict(destination=tmp_path / "stardict.db", url="ftp://example.com/a.zip")

    def fail_http(req, timeout=60):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(dict_mod.urllib.request, "urlopen", fail_http)
    with pytest.raises(DictionaryError, match="HTTP 404"):
        download_ecdict(destination=tmp_path / "stardict.db")
