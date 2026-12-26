import hashlib
import json
from pathlib import Path

input_path = Path(
    r"C:\Users\johan\Desktop\Unsupervised\archive - Kopie\arxiv-metadata-oai-snapshot.json"
)
output_dir = Path(r"C:\Users\johan\Desktop\Unsupervised\14 dateien")
report_path = output_dir / "duplicate_analysis_fourth_script.txt"

output_dir.mkdir(parents=True, exist_ok=True)

# hash -> [occurrences, first_line]
line_hashes = {}
abstract_hashes = {}

total_lines = 0
valid_json = 0
missing_abstract = 0
invalid_json = 0

with input_path.open("rb") as source:
    for line_number, raw_line in enumerate(source, start=1):
        total_lines += 1
        content = raw_line.strip()
        if not content:
            continue

        line_hash = hashlib.sha256(content).hexdigest()
        entry = line_hashes.get(line_hash)
        if entry is None:
            line_hashes[line_hash] = [1, line_number]
        else:
            entry[0] += 1

        try:
            article = json.loads(content)
            valid_json += 1
        except (json.JSONDecodeError, UnicodeDecodeError):
            invalid_json += 1
            continue

        abstract = article.get("abstract")
        if not isinstance(abstract, str) or not abstract.strip():
            missing_abstract += 1
            continue

        normalized_abstract = " ".join(abstract.split())
        abstract_hash = hashlib.sha256(
            normalized_abstract.encode("utf-8")
        ).hexdigest()
        entry = abstract_hashes.get(abstract_hash)
        if entry is None:
            abstract_hashes[abstract_hash] = [1, line_number]
        else:
            entry[0] += 1

def summarize(d):
    groups = 0
    extra = 0
    for occ, _ in d.values():
        if occ > 1:
            groups += 1
            extra += occ - 1
    return groups, extra

def get_duplicates(d):
    dups = [
        (h, occ, first)
        for h, (occ, first) in d.items()
        if occ > 1
    ]
    dups.sort(key=lambda x: (-x[1], x[2]))   # occurrences DESC, first_line ASC
    return dups

line_groups, line_extra_copies = summarize(line_hashes)
abstract_groups, abstract_extra_copies = summarize(abstract_hashes)

line_dups = get_duplicates(line_hashes)
abstract_dups = get_duplicates(abstract_hashes)

with report_path.open("w", encoding="utf-8") as report:
    report.write("Duplicate analysis of the arXiv JSONL file\n")
    report.write("=" * 45 + "\n\n")
    report.write(f"Input file: {input_path}\n")
    report.write(f"Total lines: {total_lines:,}\n")
    report.write(f"Valid JSON objects: {valid_json:,}\n")
    report.write(f"Invalid JSON lines: {invalid_json:,}\n")
    report.write(f"Missing or empty abstract: {missing_abstract:,}\n\n")

    report.write("Line duplicates\n")
    report.write("-" * 45 + "\n")
    report.write(f"Duplicate groups: {line_groups:,}\n")
    report.write(f"Additional copies beyond the first occurrence: "
                 f"{line_extra_copies:,}\n\n")

    report.write("Abstract duplicates\n")
    report.write("-" * 45 + "\n")
    report.write(f"Duplicate groups: {abstract_groups:,}\n")
    report.write(f"Additional copies beyond the first occurrence: "
                 f"{abstract_extra_copies:,}\n\n")

    for title, dups in (
        ("Line duplicate groups", line_dups),
        ("Abstract duplicate groups", abstract_dups),
    ):
        report.write(title + "\n")
        report.write("-" * 45 + "\n")
        for hash_value, occurrences, first_line in dups:
            report.write(
                f"Count: {occurrences}; "
                f"first occurrence in line: {first_line}; "
                f"SHA-256: {hash_value}\n"
            )
        report.write("\n")

print(f"Done. Report saved to:\n{report_path}")