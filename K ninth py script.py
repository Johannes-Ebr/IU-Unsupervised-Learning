import csv
from pathlib import Path

CSV_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\categories_by_year.csv"
)


def to_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def main():
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError("CSV is empty.")

    header = rows[0]
    data_rows = rows[1:]

    # Remove existing sum column if present
    if header and header[-1] == "Sum":
        header = header[:-1]
        data_rows = [row[:-1] if len(row) >= len(header) + 1 else row for row in data_rows]

    # Remove existing sum row if present (category == "Sum")
    data_rows = [row for row in data_rows if not (len(row) > 1 and row[1] == "Sum")]

    # Year columns start at index 2
    year_columns = header[2:]
    num_years = len(year_columns)

    # Convert to numbers
    numeric_data = []
    for row in data_rows:
        padded = row + [""] * (len(header) - len(row))
        numbers = [to_int(padded[2 + i]) for i in range(num_years)]
        numeric_data.append(numbers)

    # Row sums (new column "Sum")
    row_sums = [sum(numbers) for numbers in numeric_data]

    # Column sums (new row)
    column_sums = [
        sum(numeric_data[r][c] for r in range(len(numeric_data)))
        for c in range(num_years)
    ]
    grand_total = sum(column_sums)

    # Build new header
    new_header = header + ["Sum"]

    # Build data rows with row sum
    new_data_rows = []
    for original_row, numbers, row_sum in zip(data_rows, numeric_data, row_sums):
        new_row = original_row[:2] + [str(n) for n in numbers] + [str(row_sum)]
        new_data_rows.append(new_row)

    # Sum row: empty | "Sum" | year-sums | grand total
    sum_row = ["", "Sum"] + [str(s) for s in column_sums] + [str(grand_total)]

    # Write back (overwrite)
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(new_header)
        writer.writerows(new_data_rows)
        writer.writerow(sum_row)

    print(f"Done. File overwritten:\n{CSV_PATH}")
    print(f"Categories: {len(new_data_rows)}")
    print(f"Columns: {len(new_header)} (last = Sum)")
    print(f"Grand total: {grand_total:,}")


if __name__ == "__main__":
    main()