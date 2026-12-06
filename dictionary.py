"""Offline English-to-Chinese dictionary backed by ECDICT SQLite."""

import csv
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from threading import Lock
from time import monotonic
import urllib.error
import urllib.parse
import urllib.request
import zipfile

def default_dict_dir():
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    return base / "Localdict"


DEFAULT_DICT_DIR = default_dict_dir()
DEFAULT_DICT_PATH = DEFAULT_DICT_DIR / "stardict.db"
ECDICT_DOWNLOAD_URL = "https://github.com/skywind3000/ECDICT/releases/download/1.0.28/ecdict-sqlite-28.zip"
MAX_ZIP_BYTES = 512 * 1024 * 1024
MAX_DB_BYTES = 2 * 1024 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 64 * 1024
DOWNLOAD_TIMEOUT = 60
PROGRESS_INTERVAL = 0.15

ENGLISH_WORD = re.compile(r"^[A-Za-z][A-Za-z0-9'\u2019\- .]{0,79}$")
CHINESE_TARGET = re.compile(r"(中文|汉语|漢語|华语|華語|chinese|\bzh\b|zh[-_])", re.IGNORECASE)
EXCHANGE_LEMMA = re.compile(r"(?:^|/)0:([^/]+)")
POS_ALIAS = re.compile(r"^(a|ad|int)\.(?=\s|[^\x00-\x7f])", re.IGNORECASE)
POS_TIGHT = re.compile(
    r"^(adj|adv|aux|art|conj|det|interj|num|pron|prep|n|v|vi|vt)\.(?=[^\x00-\x7f])", re.IGNORECASE
)
POS_MAP = {"a": "adj", "ad": "adv", "int": "interj"}

CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS stardict (
    id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    word VARCHAR(64) COLLATE NOCASE NOT NULL UNIQUE,
    phonetic VARCHAR(64),
    definition TEXT,
    translation TEXT,
    exchange TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS stardict_word ON stardict (word);
"""


class DictionaryError(Exception):
    pass


def resolve_dict_path(custom_path=""):
    value = custom_path.strip()
    return Path(value).expanduser() if value else DEFAULT_DICT_PATH


def supports_target(target):
    return bool(CHINESE_TARGET.search(target or ""))


OUTER_WRAP = "\"'()[]{}“”‘’《》【】"
TRAILING_PUNCT = ",;:.!?，；：。！？"


def is_english_query(text):
    value = text.strip()
    return bool(value and "\n" not in value and "\r" not in value and ENGLISH_WORD.match(value))


def lookup_queries(text):
    """Return candidate English word/phrase queries, tolerating surrounding punctuation in selections."""
    raw = text.strip()
    if not raw or "\n" in raw or "\r" in raw:
        return []
    queries = []
    if is_english_query(raw):
        queries.append(raw)
    trimmed = raw.strip(OUTER_WRAP).rstrip(TRAILING_PUNCT).strip(OUTER_WRAP).strip()
    if trimmed and trimmed != raw and len(trimmed.split()) <= 4 and is_english_query(trimmed):
        queries.append(trimmed)
    return queries


def normalize_translation(text):
    cleaned = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\r\n", "\n")
    lines = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            continue
        alias = POS_ALIAS.match(line)
        if alias:
            line = POS_MAP[alias.group(1).lower()] + "." + line[alias.end():]
        line = POS_TIGHT.sub(r"\1. ", line, count=1)
        lines.append(line)
    return "\n".join(lines)


def format_entry(query, matched_word, phonetic, translation):
    body = normalize_translation(translation)
    if not body:
        return ""
    header_parts = []
    if matched_word and matched_word.casefold() != query.casefold():
        header_parts.append(matched_word)
    mark = (phonetic or "").strip().strip("/[]")
    if mark:
        header_parts.append(f"/{mark}/")
    if header_parts:
        return f"{'  '.join(header_parts)}\n{body}"
    return body


def stem_candidates(word):
    """Yield plausible base forms for common English inflections."""
    seen = {word.casefold()}
    candidates = []

    def add(value):
        cleaned = value.strip()
        key = cleaned.casefold()
        if len(cleaned) >= 2 and key not in seen:
            seen.add(key)
            candidates.append(cleaned)

    base = word.strip()
    for suffix in ("'s", "\u2019s", "'", "\u2019"):
        if base.endswith(suffix) and len(base) > len(suffix) + 1:
            base = base[:-len(suffix)]
            add(base)
            break

    lower = base.lower()
    if lower.endswith("ies") and len(lower) > 3:
        add(lower[:-3] + "y")
    if lower.endswith("ves") and len(lower) > 3:
        add(lower[:-3] + "f")
        add(lower[:-3] + "fe")
    if lower.endswith("es") and len(lower) > 3:
        add(lower[:-2])
        add(lower[:-1])
    if lower.endswith("s") and not lower.endswith("ss") and len(lower) > 2:
        add(lower[:-1])

    if lower.endswith("ied") and len(lower) > 3:
        add(lower[:-3] + "y")
    if lower.endswith("ed") and len(lower) > 3:
        add(lower[:-2])
        add(lower[:-1])
        if len(lower) > 4 and lower[-3] == lower[-4]:
            add(lower[:-3])

    if lower.endswith("ying") and len(lower) > 4:
        add(lower[:-4] + "ie")
    if lower.endswith("ing") and len(lower) > 4:
        add(lower[:-3])
        add(lower[:-3] + "e")
        if len(lower) > 5 and lower[-4] == lower[-5]:
            add(lower[:-4])

    if lower.endswith("ier") and len(lower) > 3:
        add(lower[:-3] + "y")
    if lower.endswith("er") and len(lower) > 3:
        add(lower[:-2])
        add(lower[:-1])
        if len(lower) > 4 and lower[-3] == lower[-4]:
            add(lower[:-3])

    if lower.endswith("iest") and len(lower) > 4:
        add(lower[:-4] + "y")
    if lower.endswith("est") and len(lower) > 4:
        add(lower[:-3])
        add(lower[:-2])
        if len(lower) > 5 and lower[-4] == lower[-5]:
            add(lower[:-4])

    return candidates


def validate_database(path, *, exact_count=True):
    """Verify an ECDICT SQLite database and return its word count."""
    db_path = Path(path)
    if not db_path.is_file():
        raise DictionaryError(f"词典文件不存在：{db_path}")
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise DictionaryError(f"无法打开 SQLite 词典：{error}") from None
    try:
        columns = {row[1].lower() for row in conn.execute("PRAGMA table_info(stardict)")}
        if not {"word", "translation"}.issubset(columns):
            raise DictionaryError("词典文件缺少 stardict 表或必要字段（word、translation）。")
        if conn.execute("SELECT 1 FROM stardict LIMIT 1").fetchone() is None:
            raise DictionaryError("词典文件中没有词条。")
        if not exact_count and "id" in columns:
            count = conn.execute("SELECT MAX(id) FROM stardict").fetchone()[0] or 0
        else:
            count = conn.execute("SELECT COUNT(*) FROM stardict").fetchone()[0]
        if count <= 0:
            raise DictionaryError("词典文件中没有词条。")
        return int(count)
    except sqlite3.Error as error:
        raise DictionaryError(f"词典文件格式无效：{error}") from None
    finally:
        conn.close()


class OfflineDictionary:
    """Thread-safe reader for an ECDICT SQLite database."""

    def __init__(self):
        self._lock = Lock()
        self._conn = None
        self._signature = None
        self._columns = frozenset()

    def close(self):
        with self._lock:
            self._close_locked()

    def _close_locked(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
            self._signature = None
            self._columns = frozenset()

    def _connection(self, path):
        resolved = path.resolve()
        try:
            stat = resolved.stat()
        except OSError:
            self._close_locked()
            return None
        signature = (resolved, stat.st_mtime_ns, stat.st_size)
        if self._conn is not None and self._signature == signature:
            return self._conn
        self._close_locked()
        try:
            conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, check_same_thread=False)
            columns = frozenset(row[1].lower() for row in conn.execute("PRAGMA table_info(stardict)"))
            if not {"word", "translation"}.issubset(columns):
                conn.close()
                return None
        except sqlite3.Error:
            return None
        self._conn = conn
        self._signature = signature
        self._columns = columns
        return conn

    def _query_word(self, conn, word):
        phonetic_col = "phonetic" if "phonetic" in self._columns else "''"
        exchange_col = "exchange" if "exchange" in self._columns else "''"
        return conn.execute(
            f"SELECT word, {phonetic_col}, translation, {exchange_col} "
            "FROM stardict WHERE word = ? COLLATE NOCASE LIMIT 1",
            (word,),
        ).fetchone()

    def lookup(self, text, custom_path=""):
        queries = lookup_queries(text)
        if not queries:
            return None
        path = resolve_dict_path(custom_path)
        with self._lock:
            conn = self._connection(path)
            if conn is None:
                return None
            try:
                for query in queries:
                    row = self._query_word(conn, query)
                    if row is not None:
                        matched, phonetic, translation, exchange = row
                        formatted = format_entry(query, matched, phonetic, translation or "")
                        if formatted:
                            return formatted
                        if exchange:
                            lemma_match = EXCHANGE_LEMMA.search(exchange)
                            if lemma_match:
                                lemma_row = self._query_word(conn, lemma_match.group(1))
                                if lemma_row is not None:
                                    formatted = format_entry(query, lemma_row[0], lemma_row[1], lemma_row[2] or "")
                                    if formatted:
                                        return formatted

                for query in queries:
                    if " " in query:
                        continue
                    for candidate in stem_candidates(query):
                        row = self._query_word(conn, candidate)
                        if row is not None:
                            formatted = format_entry(query, row[0], row[1], row[2] or "")
                            if formatted:
                                return formatted
            except sqlite3.Error:
                self._close_locked()
                return None
        return None


default_dictionary = OfflineDictionary()


def dictionary_ready(custom_path=""):
    path = resolve_dict_path(custom_path)
    if not path.is_file():
        return False
    try:
        validate_database(path, exact_count=False)
        return True
    except DictionaryError:
        return False


def dictionary_summary(custom_path=""):
    """Return (ready, count, path) without raising."""
    path = resolve_dict_path(custom_path)
    if not path.is_file():
        return False, 0, path
    try:
        return True, validate_database(path, exact_count=False), path
    except DictionaryError:
        return False, 0, path


def build_sqlite_from_csv(csv_path, destination=DEFAULT_DICT_PATH, progress=None):
    """Convert an ECDICT CSV file into an indexed SQLite database atomically."""
    source = Path(csv_path)
    target = Path(destination)
    if not source.is_file():
        raise DictionaryError(f"CSV 文件不存在：{source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ecdict-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    inserted = 0
    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA journal_mode = MEMORY")
            conn.executescript(CREATE_SCHEMA)
            with source.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    raise DictionaryError("CSV 文件缺少表头。")
                fields = {name.strip().lower(): name for name in reader.fieldnames if name}
                if "word" not in fields or "translation" not in fields:
                    raise DictionaryError("CSV 文件必须包含 word 和 translation 列。")
                word_col = fields["word"]
                trans_col = fields["translation"]
                phon_col = fields.get("phonetic")
                def_col = fields.get("definition")
                exch_col = fields.get("exchange")

                batch = []
                for row in reader:
                    word = (row.get(word_col) or "").strip()
                    if not word:
                        continue
                    batch.append((
                        word,
                        (row.get(phon_col) or "").strip() if phon_col else "",
                        (row.get(def_col) or "").strip() if def_col else "",
                        (row.get(trans_col) or "").strip(),
                        (row.get(exch_col) or "").strip() if exch_col else "",
                    ))
                    if len(batch) >= 5000:
                        conn.executemany(
                            "INSERT OR IGNORE INTO stardict (word, phonetic, definition, translation, exchange) "
                            "VALUES (?, ?, ?, ?, ?)",
                            batch,
                        )
                        inserted += len(batch)
                        batch.clear()
                        if progress is not None:
                            progress(f"正在导入词典… 已处理 {inserted:,} 条")
                if batch:
                    conn.executemany(
                        "INSERT OR IGNORE INTO stardict (word, phonetic, definition, translation, exchange) "
                        "VALUES (?, ?, ?, ?, ?)",
                        batch,
                    )
                    inserted += len(batch)
            conn.commit()
        finally:
            conn.close()
        count = validate_database(tmp_path)
        default_dictionary.close()
        tmp_path.replace(target)
        return target, count
    except DictionaryError:
        tmp_path.unlink(missing_ok=True)
        raise
    except (OSError, csv.Error, sqlite3.Error, UnicodeDecodeError) as error:
        tmp_path.unlink(missing_ok=True)
        raise DictionaryError(f"导入 CSV 词典失败：{error}") from None


def extract_dictionary_zip(zip_path, destination=DEFAULT_DICT_PATH, progress=None):
    """Extract an ECDICT .db/.sqlite or .csv entry from a zip archive into destination."""
    archive_path = Path(zip_path)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [info for info in archive.infolist() if not info.is_dir()]
            db_member = next(
                (info for info in members if Path(info.filename).suffix.lower() in {".db", ".sqlite", ".sqlite3"}),
                None,
            )
            csv_member = next(
                (info for info in members if Path(info.filename).suffix.lower() == ".csv"),
                None,
            )
            if db_member is None and csv_member is None:
                raise DictionaryError("压缩包中未找到 .db、.sqlite 或 .csv 词典文件。")
            chosen = db_member or csv_member
            if chosen.file_size > MAX_DB_BYTES:
                raise DictionaryError("词典文件体积异常，已取消导入。")

            fd, tmp_name = tempfile.mkstemp(prefix=".ecdict-", suffix=".tmp", dir=target.parent)
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                if progress is not None:
                    progress("正在解压词典文件…")
                written = 0
                with archive.open(chosen) as src, tmp_path.open("wb") as dst:
                    while True:
                        chunk = src.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_DB_BYTES:
                            raise DictionaryError("词典文件解压体积超出限制，已取消导入。")
                        dst.write(chunk)
                if db_member is not None:
                    count = validate_database(tmp_path)
                    default_dictionary.close()
                    tmp_path.replace(target)
                    return target, count
                return build_sqlite_from_csv(tmp_path, target, progress=progress)
            finally:
                tmp_path.unlink(missing_ok=True)
    except DictionaryError:
        raise
    except (OSError, zipfile.BadZipFile) as error:
        raise DictionaryError(f"无法解压词典压缩包：{error}") from None


def import_dictionary(source_path, destination=DEFAULT_DICT_PATH, progress=None):
    """Import a .db/.sqlite (in place), .csv, or .zip ECDICT file.

    Returns (db_path, entry_count, custom_path_value) where custom_path_value is ""
    when installed to the default path or str(db_path) when referencing an external .db.
    """
    source = Path(source_path).expanduser()
    if not source.is_file():
        raise DictionaryError(f"找不到文件：{source}")
    suffix = source.suffix.lower()
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        count = validate_database(source)
        default_dictionary.close()
        resolved = source.resolve()
        custom = "" if resolved == Path(destination).resolve() else str(resolved)
        return resolved, count, custom
    if suffix == ".csv":
        db_path, count = build_sqlite_from_csv(source, destination, progress=progress)
        return db_path, count, ""
    if suffix == ".zip":
        db_path, count = extract_dictionary_zip(source, destination, progress=progress)
        return db_path, count, ""
    raise DictionaryError("仅支持 .db、.sqlite、.csv 或 .zip 格式的 ECDICT 词典文件。")


def download_ecdict(destination=DEFAULT_DICT_PATH, url=ECDICT_DOWNLOAD_URL, progress=None):
    """Download the official ECDICT SQLite release zip and install it to destination."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise DictionaryError("词典下载地址无效。")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ecdict-dl-", suffix=".zip", dir=target.parent)
    os.close(fd)
    zip_path = Path(tmp_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Translate-Anywhere"})
        if progress is not None:
            progress("正在连接词典下载源…")
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
            length_header = response.headers.get("Content-Length")
            total = int(length_header) if length_header and length_header.isdigit() else 0
            if total > MAX_ZIP_BYTES:
                raise DictionaryError("下载文件体积超出限制。")
            downloaded = 0
            last_report = 0.0
            with zip_path.open("wb") as handle:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > MAX_ZIP_BYTES:
                        raise DictionaryError("下载文件体积超出限制。")
                    handle.write(chunk)
                    now = monotonic()
                    if progress is not None and (now - last_report >= PROGRESS_INTERVAL or (total and downloaded >= total)):
                        last_report = now
                        if total:
                            percent = min(100, downloaded * 100 // total)
                            progress(f"正在下载 ECDICT 词典… {percent}% ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
                        else:
                            progress(f"正在下载 ECDICT 词典… {downloaded / 1048576:.1f} MB")
        return extract_dictionary_zip(zip_path, target, progress=progress)
    except DictionaryError:
        raise
    except urllib.error.HTTPError as error:
        raise DictionaryError(f"下载词典失败（HTTP {error.code}），可手动下载后点击「导入…」。") from None
    except OSError:
        raise DictionaryError("无法连接词典下载源，请检查网络，或手动下载 ECDICT 后点击「导入…」。") from None
    finally:
        zip_path.unlink(missing_ok=True)
