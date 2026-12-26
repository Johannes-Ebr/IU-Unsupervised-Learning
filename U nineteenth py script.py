import sqlite3
from pathlib import Path

import joblib

# ====================== Paths & Settings ======================
DB_PATH = Path(r"/home/joh/wsl-IU-unsupervised/arxiv_metadata_wsl.sqlite")

CLUSTER_NAMES_PATH = Path(
    r"/mnt/c/Users/johan/Desktop/ML pipeline/4 HDBSCAN/cluster_names.joblib"
)

OUTPUT_TXT = Path(
    r"/mnt/c/Users/johan/Desktop/ML pipeline/4 HDBSCAN/top20_newest_clusters_examples.txt"
)

TOP_N = 20                  # number of newest clusters to export
ARTICLES_PER_CLUSTER = 4    # how many example articles per cluster
CURRENT_YEAR = 2026         # only used for display (optional)


def load_cluster_names():
    if not CLUSTER_NAMES_PATH.exists():
        print(f"Warning: cluster_names.joblib not found at\n{CLUSTER_NAMES_PATH}")
        print("Continuing without names...\n")
        return {}
    names = joblib.load(CLUSTER_NAMES_PATH)
    print(f"Loaded names for {len(names):,} clusters.")
    return names


def get_name(cluster_id, cluster_names):
    terms = cluster_names.get(int(cluster_id), [])
    return " | ".join(terms) if terms else "Unnamed"


def main():
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    cluster_names = load_cluster_names()

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # ---------- Dynamically get the top-N newest clusters ----------
        cursor.execute("""
            SELECT
                cluster_id,
                COUNT(*) AS cluster_size,
                AVG(v1_year) AS avg_v1_year
            FROM papers
            WHERE cluster_id IS NOT NULL
              AND cluster_id != -1
              AND v1_year IS NOT NULL
            GROUP BY cluster_id
            HAVING COUNT(*) >= 10
            ORDER BY avg_v1_year DESC
            LIMIT ?
        """, (TOP_N,))

        top_clusters = cursor.fetchall()

        if not top_clusters:
            print("No clusters found.")
            return

        print(f"Exporting the {len(top_clusters)} newest clusters...\n")

        with OUTPUT_TXT.open("w", encoding="utf-8") as f:
            f.write(f"Top {TOP_N} newest clusters – the first {ARTICLES_PER_CLUSTER} articles each\n")
            f.write("=" * 80 + "\n\n")

            for rank, cluster_row in enumerate(top_clusters, start=1):
                cluster_id = cluster_row["cluster_id"]
                avg_year = cluster_row["avg_v1_year"]
                size = cluster_row["cluster_size"]
                age = CURRENT_YEAR - avg_year if avg_year else None
                name = get_name(cluster_id, cluster_names)

                # Cluster header
                f.write(f"CLUSTER {cluster_id}  (rank {rank} of the newest)\n")
                f.write(f"Name:           {name}\n")
                f.write(f"Cluster size:   {size:,}\n")
                f.write(f"Avg v1_year:    {avg_year:.2f}" if avg_year else "Avg v1_year:    -")
                if age is not None:
                    f.write(f"   |   Age: {age:.2f} years\n")
                else:
                    f.write("\n")
                f.write("=" * 80 + "\n")

                # Fetch the newest N articles of this cluster
                cursor.execute("""
                    SELECT id, title, abstract, categories, v1_year,
                           membership_probability, outlier_score
                    FROM papers
                    WHERE cluster_id = ?
                      AND abstract IS NOT NULL
                    ORDER BY v1_year DESC, id
                    LIMIT ?
                """, (cluster_id, ARTICLES_PER_CLUSTER))

                rows = cursor.fetchall()

                if not rows:
                    f.write("No articles found.\n\n")
                    continue

                for i, row in enumerate(rows, start=1):
                    f.write(f"\n--- Article {i} ---\n")
                    f.write(f"id:                 {row['id']}\n")
                    f.write(f"v1_year:            {row['v1_year']}\n")
                    f.write(f"membership_prob:    {row['membership_probability']:.4f}\n")
                    f.write(f"outlier_score:      {row['outlier_score']:.4f}\n")
                    f.write(f"categories:         {row['categories'] or '-'}\n")
                    f.write(f"title:              {row['title'] or '-'}\n")
                    f.write("abstract:\n")
                    abstract = (row["abstract"] or "").strip()
                    f.write(abstract + "\n")
                    f.write("-" * 80 + "\n")

                f.write("\n\n")

    print(f"Done. File written: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()