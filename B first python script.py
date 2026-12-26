import csv
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

SOURCE = Path(
    r"C:\Users\johan\Desktop\Unsupervised\archive - Kopie"
    r"\arxiv-metadata-oai-snapshot.json"
)
OUTPUT_DIR = Path(r"C:\Users\johan\Desktop\Unsupervised\14 dateien")

KEYS = (
    "id", "submitter", "authors", "title", "comments", "journal-ref",
    "doi", "report-no", "categories", "license", "abstract", "versions",
    "update_date", "authors_parsed",
)
KEY_SET = set(KEYS)


def csv_value(value):
    """CSV cell: save nested values as JSON text."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write_jsonl(file, obj):
    file.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Source file not found: {SOURCE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    missing_counts = Counter()

    with ExitStack() as stack:
        writers = {}
        for key in KEYS:
            f = stack.enter_context(
                (OUTPUT_DIR / f"{key}.csv").open(
                    "w", encoding="utf-8-sig", newline=""
                )
            )
            writer = csv.writer(f)
            if key == "id":
                writer.writerow(["id"])
            else:
                writer.writerow(["record_id", "value"])
            writers[key] = writer

        # Checks unexpected fields / invalid lines
        remainder = stack.enter_context(
            (OUTPUT_DIR / "rest.jsonl").open("w", encoding="utf-8")
        )

        with SOURCE.open("r", encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():  # skip empty / whitespace-only lines
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    counts["invalid_lines"] += 1
                    write_jsonl(remainder, {
                        "line": line_number,
                        "type": "invalid_json",
                        "error": str(e),
                        "raw": line.rstrip("\r\n"),
                    })
                    continue

                if not isinstance(obj, dict):
                    counts["not_objects"] += 1
                    write_jsonl(remainder, {
                        "line": line_number,
                        "type": "not_json_object",
                        "value": obj,
                    })
                    continue

                counts["objects"] += 1
                record_id = csv_value(obj.get("id", ""))

                # Export all present expected properties
                for key in KEYS:
                    if key in obj:
                        if key == "id":
                            writers[key].writerow([csv_value(obj[key])])
                        else:
                            writers[key].writerow([record_id, csv_value(obj[key])])
                        counts[f"exported:{key}"] += 1
                    else:
                        missing_counts[key] += 1

                # Record unknown properties in the check file
                unknown = {k: v for k, v in obj.items() if k not in KEY_SET}
                if unknown:
                    counts["objects_with_unknown_properties"] += 1
                    write_jsonl(remainder, {
                        "line": line_number,
                        "unknown": unknown,
                    })

    print(f"Objects read: {counts['objects']}")
    for key in KEYS:
        print(f"{key}: {counts[f'exported:{key}']} values exported")

    if missing_counts:
        print("\nMissing expected properties:")
        for key, count in missing_counts.items():
            if count:
                print(f"  {key}: missing in {count} object(s)")

    print(f"\nInvalid JSON lines: {counts['invalid_lines']}")
    print(f"Lines without JSON object: {counts['not_objects']}")
    print(f"Check file: {OUTPUT_DIR / 'rest.jsonl'}")


if __name__ == "__main__":
    main()