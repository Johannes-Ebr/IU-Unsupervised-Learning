import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt


DB_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\arxiv_metadata.sqlite"
)
OUTPUT_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\articles_by_year.png"
)

years = list(range(2007, 2027))
counts_by_year = {year: 0 for year in years}

with sqlite3.connect(DB_PATH) as connection:
    results = connection.execute("""
        SELECT CAST("v1_year" AS INTEGER), COUNT(*)
        FROM "papers"
        WHERE "v1_year" IS NOT NULL
        GROUP BY CAST("v1_year" AS INTEGER)
    """).fetchall()

for year, count in results:
    if year in counts_by_year:
        counts_by_year[year] = count

counts = [counts_by_year[year] for year in years]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar([str(year) for year in years], counts)

ax.set_title("Number of articles by v1 year")
ax.set_xlabel("Year of first version (v1)")
ax.set_ylabel("Number of articles")
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.3)
ax.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=3)

fig.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=150)
plt.close(fig)

print(f"Chart saved to:\n{OUTPUT_PATH}")