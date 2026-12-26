import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


CSV_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\categories_by_year.csv"
)
OUTPUT_DIR = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\176 Bilder"
)


def to_int(value):
    """Treat empty or invalid CSV values as 0."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


# Read CSV
with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
    rows = list(csv.reader(csv_file))

if not rows:
    raise ValueError("The CSV file is empty.")

header = rows[0]

# The first column is the number, the second is the category name.
# The last column is the sum across all years.
if header[-1] != "Sum":
    raise ValueError("The CSV does not contain the expected sum column 'Sum'.")

years = header[2:-1]
data_rows = rows[1:]

# Look for the totals row at the bottom
totals_row = next(
    (
        row for row in data_rows
        if len(row) > 1 and row[1] == "Sum"
    ),
    None,
)

if totals_row:
    annual_totals = [to_int(value) for value in totals_row[2:2 + len(years)]]
else:
    # If no totals row is present, calculate annual totals from the categories.
    annual_totals = [
        sum(
            to_int(row[2 + i])
            for row in data_rows
            if len(row) > 1 and row[1] != "Sum"
        )
        for i in range(len(years))
    ]

# Remove the totals row from the categories
category_rows = [
    row for row in data_rows
    if len(row) > 1 and row[1] != "Sum"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for row in category_rows:
    number = row[0]
    category = row[1]

    counts = [
        to_int(row[2 + i]) if len(row) > 2 + i else 0
        for i in range(len(years))
    ]

    percentages = [
        (count / annual_total * 100) if annual_total > 0 else 0
        for count, annual_total in zip(counts, annual_totals)
    ]

    # Remove invalid characters from the filename
    safe_category = re.sub(r'[<>:"/\\|?*]', "_", category)
    filename = f"{int(number):03d}_{safe_category}.png"

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, percentages, marker="o", linewidth=2)

    ax.set_title(f"{category}: Share of all categories")
    ax.set_xlabel("Year")
    ax.set_ylabel("Share (%)")
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45)
    ax.grid(True, alpha=0.3)

    # Individual automatic y-scale for each category
    max_percentage = max(percentages, default=0)
    ax.set_ylim(0, max_percentage * 1.15 if max_percentage > 0 else 1)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)

print(f"{len(category_rows)} images saved in:")
print(OUTPUT_DIR)