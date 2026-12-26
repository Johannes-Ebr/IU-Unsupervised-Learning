import json
from collections import Counter
from pathlib import Path

SOURCE = Path(
    r"C:\Users\johan\Desktop\Unsupervised\archive - Kopie"
    r"\arxiv-metadata-oai-snapshot.json"
)
REPORT = Path(
    r"C:\Users\johan\Desktop\Unsupervised\14 dateien"
    r"\report_third_py_script.txt"
)

STANDARD_JSON_TYPES = ["null", "bool", "string", "number", "array", "object"]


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


def add_distribution(lines, title, counter, uniform_note=None):
    lines.append(f"\n{title}")
    if not counter:
        lines.append("  no values")
        return

    for value, count in sorted(counter.items(), key=lambda item: item[0]):
        lines.append(f"  {value}: {count}")

    if len(counter) == 1:
        if uniform_note:
            lines.append(f"  {uniform_note}")
        else:
            lines.append(r"  --> completely uniform")


def add_type_distribution(lines, title, counter):
    """Report JSON-type counters, always showing the standard types
    (including explicit zeros) and noting when the distribution is uniform."""
    lines.append(f"\n{title}")
    if not any(counter.values()):
        lines.append("  no values")
        return

    # Always emit the standard types; append any unexpected types that appeared
    extras = sorted(t for t in counter if t not in STANDARD_JSON_TYPES)
    ordered = STANDARD_JSON_TYPES + extras

    non_zero = 0
    for t in ordered:
        count = counter.get(t, 0)
        lines.append(f"  {t}: {count}")
        if count > 0:
            non_zero += 1

    if non_zero == 1:
        lines.append(r"  --> completely uniform")


record_count = 0
bad_json_lines = 0
non_object_lines = 0

missing = Counter()
non_array = Counter()

# Number of elements in the outer array – per article
versions_array_lengths = Counter()
authors_array_lengths = Counter()

# Structure of the elements in the versions array
versions_item_types = Counter()
versions_dict_key_counts = Counter()
versions_dict_keysets = Counter()
versions_dict_value_types = Counter()

# Structure of the elements in the authors_parsed array
authors_item_types = Counter()
authors_inner_list_lengths = Counter()
authors_inner_element_types = Counter()

with SOURCE.open("r", encoding="utf-8-sig") as source:
    for line in source:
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

        record_count += 1

        # versions
        if "versions" not in record:
            missing["versions"] += 1
        elif not isinstance(record["versions"], list):
            non_array[("versions", json_type(record["versions"]))] += 1
        else:
            versions = record["versions"]
            versions_array_lengths[len(versions)] += 1

            for item in versions:
                item_type = json_type(item)
                versions_item_types[item_type] += 1

                if isinstance(item, dict):
                    versions_dict_key_counts[len(item)] += 1
                    versions_dict_keysets[tuple(sorted(item.keys()))] += 1

                    for value in item.values():
                        versions_dict_value_types[json_type(value)] += 1

        # authors_parsed
        if "authors_parsed" not in record:
            missing["authors_parsed"] += 1
        elif not isinstance(record["authors_parsed"], list):
            non_array[("authors_parsed",
                       json_type(record["authors_parsed"]))] += 1
        else:
            authors = record["authors_parsed"]
            authors_array_lengths[len(authors)] += 1

            for item in authors:
                item_type = json_type(item)
                authors_item_types[item_type] += 1

                if isinstance(item, list):
                    authors_inner_list_lengths[len(item)] += 1

                    for value in item:
                        authors_inner_element_types[json_type(value)] += 1


lines = [
    f"Valid JSON objects (articles) read: {record_count}",
    f"Lines that failed to parse as JSON: {bad_json_lines}",
    f"Lines that parsed but were not JSON objects: {non_object_lines}",
]

add_distribution(
    lines,
    "versions: distribution of array lengths (how many version objects each article has)",
    versions_array_lengths,
)
add_type_distribution(
    lines,
    "versions: JSON types of every element found inside the arrays:",
    versions_item_types,
)
add_distribution(
    lines,
    "versions: number of keys in each object inside the arrays:",
    versions_dict_key_counts,
    uniform_note=(
        "completely uniform: every version object always has exactly this many "
        "key-value pairs (the outer 'versions' array can still vary in length)"
    ),
)
add_distribution(
    lines,
    "versions: observed key combinations (sorted tuples) of objects inside the arrays:",
    versions_dict_keysets,
    uniform_note=(
        "completely uniform: every version object always has exactly these keys"
    ),
)
add_type_distribution(
    lines,
    "versions: JSON types of all values stored inside those version objects:",
    versions_dict_value_types,
)

add_distribution(
    lines,
    "authors_parsed: distribution of outer-array lengths (how many author entries each article has)",
    authors_array_lengths,
)
add_type_distribution(
    lines,
    "authors_parsed: JSON types of every element in the outer arrays:",
    authors_item_types,
)
add_distribution(
    lines,
    "authors_parsed: distribution of lengths of the inner lists (name-component counts)",
    authors_inner_list_lengths,
)
add_type_distribution(
    lines,
    "authors_parsed: JSON types of every element found inside those inner lists:",
    authors_inner_element_types,
)

add_distribution(
    lines,
    "Keys that were completely missing from some articles",
    missing,
)
add_distribution(
    lines,
    "Cases where the value for a key existed but was not an array (key, actual JSON type)",
    non_array,
)

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to:\n{REPORT}")