import csv
from pathlib import Path

import matplotlib.pyplot as plt


CSV_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\categories_by_year.csv"
)
OUTPUT_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\category_usage_by_year.png"
)


def to_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
    rows = list(csv.reader(csv_file))

header = rows[0]
years = header[2:-1]  # Columns C to V: 2007 to 2026

# Look for the totals row
totals_row = next(
    (row for row in rows[1:] if len(row) > 1 and row[1] == "Sum"),
    None,
)

if totals_row is None:
    raise ValueError("No totals row with 'Sum' found in column B.")

values = [
    to_int(totals_row[2 + i])
    for i in range(len(years))
]

# Create bar chart
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(years, values)

ax.set_title("Usage of all categories per year")
ax.set_xlabel("Year")
ax.set_ylabel("Number of category usages")
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.3)

# Show values above the bars
ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=3)

fig.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=150)
plt.close(fig)

print(f"Chart saved to:\n{OUTPUT_PATH}")