import json
import sqlite3
from pathlib import Path

# Input file
source = Path(
    r"C:\Users\johan\Desktop\Unsupervised\2,\arxiv-metadata-dedupliziert.jsonl"
)

# Output folder and database file
output_dir = Path(r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt")
output_dir.mkdir(parents=True, exist_ok=True)
database = output_dir / "arxiv_metadata.sqlite"

columns = [
    "id",
    "submitter",
    "authors",
    "title",
    "comments",
    "journal-ref",
    "doi",
    "report-no",
    "categories",
    "license",
    "abstract",
    "versions",
    "update_date",
    "authors_parsed",
]

# Create a fresh database on re-run.
if database.exists():
    database.unlink()

quoted_columns = ", ".join(f'"{column}" TEXT' for column in columns)
quoted_names = ", ".join(f'"{column}"' for column in columns)
placeholders = ", ".join("?" for _ in columns)

insert_sql = f"""
    INSERT OR REPLACE INTO papers ({quoted_names})
    VALUES ({placeholders})
"""

batch_size = 10_000
batch = []
processed = 0

with sqlite3.connect(database) as connection:
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute(f"""
        CREATE TABLE papers (
            {quoted_columns},
            PRIMARY KEY ("id")
        )
    """)

    with source.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in line {line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} does not contain a JSON object."
                )

            values = []
            for column in columns:
                value = record.get(column)

                # Store nested fields as JSON text.
                if column in ("versions", "authors_parsed") and value is not None:
                    value = json.dumps(value, ensure_ascii=False)

                values.append(value)

            batch.append(values)

            if len(batch) >= batch_size:
                connection.executemany(insert_sql, batch)
                processed += len(batch)
                batch.clear()
                print(f"{processed:,} records processed")

    if batch:
        connection.executemany(insert_sql, batch)
        processed += len(batch)

    connection.commit()

print(f"Done: {processed:,} records")
print(f"Database saved to: {database}")