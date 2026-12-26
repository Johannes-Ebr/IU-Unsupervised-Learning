import json
import re
import sqlite3
from email.utils import parsedate_to_datetime

DB_PATH = r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\arxiv_metadata.sqlite"


def extract_metadata(versions_text):
    """Returns (year of v1, highest version number)."""
    if not versions_text:
        return None, None

    try:
        versions = json.loads(versions_text)
    except (TypeError, json.JSONDecodeError):
        return None, None

    if not isinstance(versions, list):
        return None, None

    v1_year = None
    version_numbers = []

    for item in versions:
        if not isinstance(item, dict):
            continue

        version_name = item.get("version", "")
        match = re.fullmatch(r"v(\d+)", version_name)

        if match:
            version_numbers.append(int(match.group(1)))

        if version_name == "v1" and v1_year is None:
            created = item.get("created")
            if created:
                try:
                    v1_year = parsedate_to_datetime(created).year
                except (TypeError, ValueError, OverflowError):
                    pass

    # For valid JSON without recognizable versions, 0 is stored.
    version_count = max(version_numbers, default=0)
    return v1_year, version_count


with sqlite3.connect(DB_PATH) as connection:
    # Determine existing columns so the script can be run again.
    existing_columns = {
        row[1] for row in connection.execute('PRAGMA table_info("papers")')
    }

    if "v1_year" not in existing_columns:
        connection.execute(
            'ALTER TABLE "papers" ADD COLUMN "v1_year" INTEGER'
        )

    if "version_count" not in existing_columns:
        connection.execute(
            'ALTER TABLE "papers" ADD COLUMN "version_count" INTEGER'
        )

    read_cursor = connection.cursor()
    update_cursor = connection.cursor()

    read_cursor.execute('SELECT rowid, "versions" FROM "papers"')
    updated_rows = 0

    while True:
        batch = read_cursor.fetchmany(5000)
        if not batch:
            break

        updates = []
        for rowid, versions_text in batch:
            v1_year, version_count = extract_metadata(versions_text)
            updates.append((v1_year, version_count, rowid))

        update_cursor.executemany(
            'UPDATE "papers" '
            'SET "v1_year" = ?, "version_count" = ? '
            'WHERE rowid = ?',
            updates,
        )
        updated_rows += len(updates)

print(f"Rows processed: {updated_rows}")
print("Columns 'v1_year' and 'version_count' have been filled.")