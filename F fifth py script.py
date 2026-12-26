import hashlib
import json
import os
import sqlite3
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

input_path = Path(
    r"C:\Users\johan\Desktop\Unsupervised\archive - Kopie"
    r"\arxiv-metadata-oai-snapshot.json"
)
output_dir = Path(r"C:\Users\johan\Desktop\Unsupervised\14 dateien")

output_path = output_dir / "arxiv-metadata-deduplicated.jsonl"
report_path = output_dir / "duplicate_analysis_fifth_script.txt"
db_path = output_dir / "duplicate_analysis_temp_fifth_script.sqlite"

output_dir.mkdir(parents=True, exist_ok=True)

if not input_path.is_file():
    raise FileNotFoundError(f"Input file not found: {input_path}")

# Remove any existing temporary database.
for suffix in ("", "-wal", "-shm"):
    candidate = Path(str(db_path) + suffix)
    if candidate.exists():
        candidate.unlink()

connection = sqlite3.connect(db_path)
connection.execute("PRAGMA journal_mode = WAL")
connection.execute("PRAGMA synchronous = NORMAL")

sqlite_version = tuple(
    int(part) for part in sqlite3.sqlite_version.split(".")[:3]
)
if sqlite_version < (3, 25, 0):
    connection.close()
    raise RuntimeError(
        "This script requires SQLite 3.25.0 or newer "
        "(for ROW_NUMBER)."
    )

connection.execute("""
    CREATE TABLE articles (
        line_no INTEGER PRIMARY KEY,
        dedup_key TEXT NOT NULL,
        v1_date TEXT
    )
""")
connection.execute("""
    CREATE TABLE keepers (
        line_no INTEGER PRIMARY KEY
    )
""")

insert_sql = """
    INSERT INTO articles (line_no, dedup_key, v1_date)
    VALUES (?, ?, ?)
"""

total_lines = 0
article_lines = 0
invalid_json = 0
missing_abstract = 0
missing_v1_date = 0
batch = []
batch_size = 10_000


def get_v1_date(article):
    """Returns v1.created as UTC ISO text or None."""
    versions = article.get("versions")
    if not isinstance(versions, list):
        return None

    for version in versions:
        if not isinstance(version, dict) or version.get("version") != "v1":
            continue

        created = version.get("created")
        if not isinstance(created, str):
            return None

        try:
            dt = parsedate_to_datetime(created)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat(
                timespec="microseconds"
            )
        except (TypeError, ValueError, OverflowError):
            return None

    return None


def flush_batch():
    if batch:
        connection.executemany(insert_sql, batch)
        connection.commit()
        batch.clear()


with input_path.open("rb") as source:
    for line_number, raw_line in enumerate(source, start=1):
        total_lines += 1
        content = raw_line.strip()

        # Empty lines are not articles and are not kept.
        if not content:
            continue

        article_lines += 1
        line_hash = hashlib.sha256(content).hexdigest()
        v1_date = None

        try:
            text = content.decode("utf-8")
            article = json.loads(text)
        except (json.JSONDecodeError, UnicodeDecodeError):
            invalid_json += 1
            # Invalid JSON lines: compare only identical line texts.
            dedup_key = "L:" + line_hash
        else:
            abstract = article.get("abstract")

            if isinstance(abstract, str) and abstract.strip():
                # Normalizes whitespace and line breaks,
                # leaves case unchanged.
                normalized_abstract = " ".join(abstract.split())
                abstract_hash = hashlib.sha256(
                    normalized_abstract.encode("utf-8")
                ).hexdigest()
                dedup_key = "A:" + abstract_hash
            else:
                missing_abstract += 1
                dedup_key = "L:" + line_hash

            v1_date = get_v1_date(article)

        if v1_date is None:
            missing_v1_date += 1

        batch.append((line_number, dedup_key, v1_date))

        if len(batch) >= batch_size:
            flush_batch()

flush_batch()

# Per duplicate group the earliest v1 date wins.
# If the date is missing, the earliest occurrence in the file wins.
connection.execute("""
    INSERT INTO keepers (line_no)
    SELECT line_no
    FROM (
        SELECT
            line_no,
            ROW_NUMBER() OVER (
                PARTITION BY dedup_key
                ORDER BY
                    (v1_date IS NULL) ASC,
                    v1_date ASC,
                    line_no ASC
            ) AS position
        FROM articles
    )
    WHERE position = 1
""")
connection.commit()

kept_count = connection.execute(
    "SELECT COUNT(*) FROM keepers"
).fetchone()[0]
removed_count = article_lines - kept_count

# The winning line numbers are matched against the source file in order,
# without holding all line numbers in memory.
keeper_cursor = connection.execute(
    "SELECT line_no FROM keepers ORDER BY line_no"
)
next_keeper = keeper_cursor.fetchone()

with input_path.open("rb") as source, output_path.open("wb") as output:
    for line_number, raw_line in enumerate(source, start=1):
        if next_keeper is not None and line_number == next_keeper[0]:
            output.write(raw_line)
            next_keeper = keeper_cursor.fetchone()

connection.close()

with report_path.open("w", encoding="utf-8") as report:
    report.write("Duplicate analysis of the arXiv JSONL file\n")
    report.write("=" * 45 + "\n\n")
    report.write(f"Input file: {input_path}\n")
    report.write(f"Output file: {output_path}\n")
    report.write(f"Total physical lines: {total_lines:,}\n")
    report.write(f"Non-empty article lines: {article_lines:,}\n")
    report.write(f"Articles kept: {kept_count:,}\n")
    report.write(f"Duplicates removed: {removed_count:,}\n")
    report.write(f"Invalid JSON lines: {invalid_json:,}\n")
    report.write(f"Missing or empty abstract: {missing_abstract:,}\n")
    report.write(f"Missing/invalid v1 date: {missing_v1_date:,}\n")

# Clean up temporary SQLite file and any WAL files.
for suffix in ("", "-wal", "-shm"):
    candidate = Path(str(db_path) + suffix)
    if candidate.exists():
        candidate.unlink()

print(f"Done. Cleaned file:\n{output_path}")
print(f"Report:\n{report_path}")