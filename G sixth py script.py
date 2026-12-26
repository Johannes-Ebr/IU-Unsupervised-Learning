import ast
import sys
import csv
import json
from collections import Counter
from pathlib import Path

csv_path = Path(
    r"C:\Users\johan\Desktop\Unsupervised\14 dateien\authors_parsed.csv"
)

output_dir = Path(r"C:\Users\johan\Desktop\Unsupervised\14 dateien")
output_path = output_dir / "authors_parsed_analysis_sixth script.txt"

# Ensure the output directory exists
output_dir.mkdir(parents=True, exist_ok=True)

rows_read = 0
bad_cells = 0
author_count = 0
author_lengths = Counter()
third_values = Counter()
examples_extra_fields = []
examples_nonempty_third = []
bad_cell_messages = []

with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10
    reader = csv.DictReader(f)

    if not reader.fieldnames or "value" not in reader.fieldnames:
        raise ValueError(f"Column 'value' not found: {reader.fieldnames}")

    for row_number, row in enumerate(reader, start=2):
        rows_read += 1
        cell = row.get("value", "")

        try:
            try:
                authors = json.loads(cell)
            except json.JSONDecodeError:
                # For cells that contain Python list representations
                authors = ast.literal_eval(cell)

            if not isinstance(authors, list):
                raise ValueError("Cell content is not a list")

        except (json.JSONDecodeError, SyntaxError, ValueError, TypeError):
            bad_cells += 1
            if bad_cells <= 5:
                bad_cell_messages.append(
                    f"Unparseable cell in CSV line {row_number}: {cell[:200]!r}"
                )
            continue

        for author in authors:
            author_count += 1

            if not isinstance(author, list):
                author_lengths["not an array"] += 1
                continue

            author_lengths[len(author)] += 1

            if len(author) >= 3:
                third = author[2]
                third_values[str(third)] += 1

                if third not in ("", None) and len(examples_nonempty_third) < 10:
                    examples_nonempty_third.append((row_number, author))

            if len(author) > 3 and len(examples_extra_fields) < 20:
                examples_extra_fields.append((row_number, author))

# Build the full report as a list of lines
lines = []

lines.append(f"CSV records read: {rows_read:,}")
lines.append(f"Unparseable cells: {bad_cells:,}")
lines.append(f"Total authors: {author_count:,}")

if bad_cell_messages:
    lines.append("")
    lines.append("Examples of unparseable cells:")
    lines.extend(bad_cell_messages)

lines.append("")
lines.append("Number of elements per author array:")
for length, count in sorted(author_lengths.items(), key=lambda x: str(x[0])):
    lines.append(f"  {length}: {count:,}")

lines.append("")
lines.append("Most common values in the third element:")
for value, count in third_values.most_common(20):
    lines.append(f"  {value!r}: {count:,}")

lines.append("")
lines.append("Examples with non-empty third element:")
for row_number, author in examples_nonempty_third:
    lines.append(f"  CSV line {row_number}: {author!r}")

lines.append("")
lines.append("Examples with more than three elements:")
for row_number, author in examples_extra_fields:
    lines.append(f"  CSV line {row_number}: {author!r}")

# Write everything to the text file
with output_path.open("w", encoding="utf-8") as out:
    out.write("\n".join(lines) + "\n")

print(f"Analysis written to: {output_path}")