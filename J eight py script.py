import csv
import json
import sqlite3
from email.utils import parsedate_to_datetime

DB_PATH = r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\arxiv_metadata.sqlite"
CSV_PATH = r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\categories_by_year.csv"

START_YEAR = 2007
END_YEAR = 2026
YEARS = list(range(START_YEAR, END_YEAR + 1))


def get_v1_year(versions_text):
    """Reads the year from the created date of version v1."""
    if not versions_text:
        return None

    try:
        versions = json.loads(versions_text)
    except (TypeError, json.JSONDecodeError):
        return None

    if not isinstance(versions, list):
        return None

    for version in versions:
        if isinstance(version, dict) and version.get("version") == "v1":
            created = version.get("created")
            if not created:
                return None

            try:
                return parsedate_to_datetime(created).year
            except (TypeError, ValueError, OverflowError):
                return None

    return None


# category -> counters for the years 2007 to 2026
counts = {}

with sqlite3.connect(DB_PATH) as connection:
    query = 'SELECT "categories", "versions" FROM "papers"'

    for categories_text, versions_text in connection.execute(query):
        # Extract year from the created date of v1
        year = get_v1_year(versions_text)

        # Categories separated by whitespace
        categories = set((categories_text or "").split())

        for category in categories:
            # Categories without a valid year are still recorded;
            # they simply receive no year counts.
            if category not in counts:
                counts[category] = [0] * len(YEARS)

            if year in YEARS:
                counts[category][year - START_YEAR] += 1


# Write CSV; utf-8-sig makes it easier to open in Excel
with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["number", "category", *YEARS])

    for number, (category, year_counts) in enumerate(counts.items(), start=1):
        writer.writerow([number, category, *year_counts])

print(f"Categories recorded: {len(counts)}")
print(f"CSV file created: {CSV_PATH}")