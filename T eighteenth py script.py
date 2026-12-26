import sqlite3
from pathlib import Path

import joblib
import pandas as pd

# ====================== Paths ======================
DB_PATH = Path(r"/home/joh/wsl-IU-unsupervised/arxiv_metadata_wsl.sqlite")

# Adjust this path if your cluster_names.joblib is in a different location
CLUSTER_NAMES_PATH = Path(
    r"/mnt/c/Users/johan/Desktop/ML pipeline/4 HDBSCAN/cluster_names.joblib"
)

OUTPUT_CSV = Path(
    r"/mnt/c/Users/johan/Desktop/ML pipeline/cluster_age_and_size_percentile.csv"
)

CURRENT_YEAR = 2026   # adjust if needed


def ensure_columns(conn):
    """Add the three new columns if they do not exist."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(papers)")
    existing = {row[1] for row in cursor.fetchall()}

    if "cluster_name" not in existing:
        cursor.execute("ALTER TABLE papers ADD COLUMN cluster_name TEXT")
    if "cluster_age" not in existing:
        cursor.execute("ALTER TABLE papers ADD COLUMN cluster_age REAL")
    if "size_percentile" not in existing:
        cursor.execute("ALTER TABLE papers ADD COLUMN size_percentile REAL")

    conn.commit()
    print("Columns checked / created: cluster_name, cluster_age, size_percentile")


def main():
    # ---------- 1. Load cluster names ----------
    if not CLUSTER_NAMES_PATH.exists():
        raise FileNotFoundError(f"cluster_names.joblib not found:\n{CLUSTER_NAMES_PATH}")

    cluster_names = joblib.load(CLUSTER_NAMES_PATH)
    print(f"Loaded names for {len(cluster_names):,} clusters.")

    with sqlite3.connect(DB_PATH) as conn:
        ensure_columns(conn)

        # ---------- 2. Aggregate cluster statistics ----------
        query = """
            SELECT
                cluster_id,
                COUNT(*) AS cluster_size,
                AVG(v1_year) AS avg_v1_year,
                MIN(v1_year) AS min_year,
                MAX(v1_year) AS max_year
            FROM papers
            WHERE cluster_id IS NOT NULL
              AND cluster_id != -1
              AND v1_year IS NOT NULL
            GROUP BY cluster_id
            HAVING COUNT(*) >= 10
        """
        df = pd.read_sql_query(query, conn)

        if df.empty:
            print("No clusters found.")
            return

        # Derived columns
        df["cluster_age"] = CURRENT_YEAR - df["avg_v1_year"]
        df["size_percentile"] = df["cluster_size"].rank(pct=True) * 100

        # Round
        df["avg_v1_year"] = df["avg_v1_year"].round(2)
        df["cluster_age"] = df["cluster_age"].round(2)
        df["size_percentile"] = df["size_percentile"].round(1)

        # ---------- 3. Build name mapping ----------
        def get_name(cid):
            terms = cluster_names.get(int(cid), [])
            return " | ".join(terms) if terms else "Unnamed"

        df["cluster_name"] = df["cluster_id"].apply(get_name)

        # Sort newest first
        df = df.sort_values("cluster_age", ascending=True).reset_index(drop=True)

        # ---------- 4. Write statistics back into the papers table ----------
        print("Updating database (this can take a while for 3.2 M rows)...")

        # Prepare updates: (cluster_name, cluster_age, size_percentile, cluster_id)
        updates = [
            (row.cluster_name, row.cluster_age, row.size_percentile, int(row.cluster_id))
            for row in df.itertuples(index=False)
        ]

        # Batch update for speed
        cursor = conn.cursor()
        cursor.executemany(
            """
            UPDATE papers
            SET cluster_name = ?,
                cluster_age = ?,
                size_percentile = ?
            WHERE cluster_id = ?
            """,
            updates,
        )

        # Handle outliers separately
        cursor.execute(
            """
            UPDATE papers
            SET cluster_name = 'Outlier',
                cluster_age = NULL,
                size_percentile = NULL
            WHERE cluster_id = -1
            """
        )

        conn.commit()
        print("Database update finished.")

    # ---------- 5. Console output + CSV (same as before) ----------
    print("\n" + df.to_string(index=False))
    print(f"\nTotal number of clusters: {len(df):,}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved cluster overview to: {OUTPUT_CSV}")

    print("\n=== Top 20 newest clusters ===")
    print(
        df.head(20)[
            ["cluster_id", "cluster_size", "avg_v1_year", "cluster_age", "size_percentile", "cluster_name"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()