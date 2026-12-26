import json
from collections import Counter
from pathlib import Path

SOURCE = Path(
    r"C:\Users\johan\Desktop\Unsupervised\archive - Kopie"
    r"\arxiv-metadata-oai-snapshot.json"
)

KEYS = (
    "id", "submitter", "authors", "title", "comments", "journal-ref",
    "doi", "report-no", "categories", "license", "abstract", "versions",
    "update_date", "authors_parsed",
)


def json_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


counts = {key: Counter() for key in KEYS}
missing = Counter()
object_count = 0
bad_json_lines = 0
non_object_lines = 0

with SOURCE.open("r", encoding="utf-8-sig") as f:
    for line in f:
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            bad_json_lines += 1
            continue

        if not isinstance(record, dict):
            non_object_lines += 1
            continue

        object_count += 1

        for key in KEYS:
            if key not in record:
                missing[key] += 1
            else:
                counts[key][json_type(record[key])] += 1

print(f"JSON objects read: {object_count}")
print(f"Invalid JSON lines: {bad_json_lines}")
print(f"Lines that were not objects: {non_object_lines}\n")

for key in KEYS:
    types = counts[key]
    present = sum(types.values())
    nested = types["array"] + types["object"]

    if present == 0:
        verdict = "NOT ASSESSABLE – key not present"
    elif nested == 0:
        verdict = "FLAT"
    else:
        verdict = "NESTED"

    type_summary = ", ".join(
        f"{name}={count}" for name, count in types.most_common()
    ) or "no values"

    print(
        f"{key}: {verdict}; "
        f"present={present}, missing={missing[key]}; "
        f"{type_summary}"
    )