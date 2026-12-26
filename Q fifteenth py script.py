from collections import Counter
import csv
import logging
import random
import sqlite3
from pathlib import Path

import hdbscan
import joblib
import numpy as np
import umap
from scipy.sparse import save_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


# =========================
# Constants and settings
# =========================

DB_PATH = Path(
    r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\arxiv_metadata.sqlite"
)

BASE_DIR = Path(r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\001a vectorization\1 (test run)")

TFIDF_DIR   = BASE_DIR / "1 TF-IDF"
SVD_DIR     = BASE_DIR / "2 TruncatedSVD"
UMAP_DIR    = BASE_DIR / "3 UMAP"
HDBSCAN_DIR = BASE_DIR / "4 HDBSCAN"


# Integer, e.g. 15_000, or "ALL".
# "ALL" is rejected for safety reasons on a large collection.
SAMPLE_SIZE = 15_000

READ_BATCH_SIZE = 5_000
MAX_ARTICLES_FOR_ALL_MODE = 50_000
RANDOM_SEED = 42

TFIDF_MAX_FEATURES = 100_000
TFIDF_MIN_DF = 3
SVD_COMPONENTS = 100

UMAP_COMPONENTS = 5
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0

HDBSCAN_MIN_CLUSTER_SIZE = 30
HDBSCAN_MIN_SAMPLES = 10

EXAMPLE_ARTICLE_LIMIT = 1_000


# =========================
# Helper functions
# =========================

def setup_logging():
    for folder in (TFIDF_DIR, SVD_DIR, UMAP_DIR, HDBSCAN_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    log_path = TFIDF_DIR.parent / "pipeline.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def select_random_articles():
    """Draws a uniformly distributed random sample using reservoir sampling."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as connection:
        total = connection.execute("""
            SELECT COUNT(*)
            FROM papers
            WHERE abstract IS NOT NULL AND trim(abstract) <> ''
        """).fetchone()[0]

        if total == 0:
            raise ValueError("No non-empty abstracts found in the database.")

        if isinstance(SAMPLE_SIZE, str) and SAMPLE_SIZE.upper() == "ALL":
            if total > MAX_ARTICLES_FOR_ALL_MODE:
                raise ValueError(
                    f"SAMPLE_SIZE='ALL' would process {total:,} articles. "
                    f"This test run is limited to at most "
                    f"{MAX_ARTICLES_FOR_ALL_MODE:,} articles. "
                    "Set SAMPLE_SIZE to a number, e.g. 15000."
                )
            target_size = total
        elif isinstance(SAMPLE_SIZE, int) and SAMPLE_SIZE > 0:
            target_size = min(SAMPLE_SIZE, total)
        else:
            raise ValueError('SAMPLE_SIZE must be a positive number or "ALL".')

        logging.info(
            "Drawing random sample: %s of %s articles",
            f"{target_size:,}",
            f"{total:,}",
        )

        random.seed(RANDOM_SEED)
        reservoir = []
        rows_seen = 0

        cursor = connection.execute("""
            SELECT id, abstract
            FROM papers
            WHERE abstract IS NOT NULL AND trim(abstract) <> ''
        """)

        with tqdm(total=total, desc="Reading database", unit="articles") as progress:
            while True:
                batch = cursor.fetchmany(READ_BATCH_SIZE)
                if not batch:
                    break

                for article_id, abstract in batch:
                    if rows_seen < target_size:
                        reservoir.append((article_id, abstract))
                    else:
                        replacement_index = random.randrange(rows_seen + 1)
                        if replacement_index < target_size:
                            reservoir[replacement_index] = (article_id, abstract)

                    rows_seen += 1

                progress.update(len(batch))

    logging.info("Sample drawn: %s articles", f"{len(reservoir):,}")
    return reservoir


def save_sample_articles(sample):
    path = TFIDF_DIR / "sample_articles.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "abstract"])
        writer.writerows(sample)

    logging.info("Sample saved: %s", path)


def write_hdbscan_outputs(sample, labels, probabilities):
    assignments_path = HDBSCAN_DIR / "hdbscan_assignments.csv"
    report_path = HDBSCAN_DIR / "cluster_report.txt"
    examples_path = HDBSCAN_DIR / "first_1000_articles_by_cluster.txt"

    # Assignment: one row per article
    with assignments_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "cluster-id", "membership_probability"])

        for (article_id, _abstract), label, probability in zip(
            sample, labels, probabilities
        ):
            writer.writerow([
                article_id,
                int(label),
                f"{float(probability):.6f}",
            ])

    # Cluster sizes and number of outliers
    label_counts = Counter(int(label) for label in labels)
    outlier_count = label_counts.pop(-1, 0)
    cluster_count = len(label_counts)

    with report_path.open("w", encoding="utf-8") as file:
        file.write(f"Articles processed: {len(sample):,}\n")
        file.write(f"Clusters found (excluding outliers): {cluster_count:,}\n")
        file.write(f"Outliers (cluster-id = -1): {outlier_count:,}\n")
        file.write("\nArticles per cluster:\n")

        for cluster_id, count in sorted(label_counts.items()):
            file.write(f"Cluster {cluster_id}: {count:,}\n")

    # Group the first up to 1,000 articles of the sample by cluster.
    example_indices = range(min(EXAMPLE_ARTICLE_LIMIT, len(sample)))
    grouped_examples = {}

    for index in example_indices:
        cluster_id = int(labels[index])
        grouped_examples.setdefault(cluster_id, []).append(index)

    with examples_path.open("w", encoding="utf-8") as file:
        file.write(
            f"Examples: up to {EXAMPLE_ARTICLE_LIMIT} articles "
            "from the drawn sample\n"
        )

        # Put outliers at the end
        cluster_ids = sorted(
            grouped_examples,
            key=lambda cluster_id: (cluster_id == -1, cluster_id),
        )

        for cluster_id in cluster_ids:
            if cluster_id == -1:
                heading = "OUTLIERS (cluster-id = -1)"
            else:
                heading = f"CLUSTER {cluster_id}"

            file.write("\n" + "=" * 80 + "\n")
            file.write(heading + "\n")
            file.write("=" * 80 + "\n")

            for index in grouped_examples[cluster_id]:
                article_id, abstract = sample[index]

                file.write(f"id from the DB-table: {article_id}\n")
                file.write(f"cluster-id: {cluster_id}\n")
                file.write(
                    "membership_probability: "
                    f"{float(probabilities[index]):.6f}\n"
                )
                file.write("abstract-text:\n")
                file.write((abstract or "").strip() + "\n")
                file.write("-" * 80 + "\n")

    logging.info("HDBSCAN assignments saved: %s", assignments_path)
    logging.info("Cluster report saved: %s", report_path)
    logging.info("Article examples saved: %s", examples_path)


# =========================
# Main pipeline
# =========================

def main():
    setup_logging()

    try:
        logging.info("Pipeline started.")

        sample = select_random_articles()
        save_sample_articles(sample)

        article_ids = [article_id for article_id, _ in sample]
        abstracts = [abstract for _, abstract in sample]

        # 1. TF-IDF
        logging.info("Starting TF-IDF vectorization.")

        vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            min_df=TFIDF_MIN_DF,
            max_df=0.95,
            ngram_range=(1, 2),
            stop_words="english",
            dtype=np.float32,
            strip_accents="unicode",
        )

        tfidf_matrix = vectorizer.fit_transform(abstracts)

        save_npz(TFIDF_DIR / "tfidf_matrix.npz", tfidf_matrix)
        joblib.dump(vectorizer, TFIDF_DIR / "tfidf_vectorizer.joblib")

        logging.info(
            "TF-IDF finished: %s articles × %s features; matrix nnz=%s",
            f"{tfidf_matrix.shape[0]:,}",
            f"{tfidf_matrix.shape[1]:,}",
            f"{tfidf_matrix.nnz:,}",
        )

        # 2. TruncatedSVD
        actual_components = min(
            SVD_COMPONENTS,
            tfidf_matrix.shape[0] - 1,
            tfidf_matrix.shape[1] - 1,
        )
        if actual_components < 2:
            raise ValueError(
                "Too few articles or TF-IDF features for TruncatedSVD."
            )

        logging.info("Starting TruncatedSVD with %s components.", actual_components)

        svd = TruncatedSVD(
            n_components=actual_components,
            n_iter=5,
            random_state=RANDOM_SEED,
        )
        svd_data = svd.fit_transform(tfidf_matrix).astype(np.float32)

        np.save(SVD_DIR / "svd_data.npy", svd_data)
        joblib.dump(svd, SVD_DIR / "svd_model.joblib")

        logging.info("TruncatedSVD finished: output shape %s", svd_data.shape)

        # 3. UMAP
        actual_neighbors = min(UMAP_NEIGHBORS, len(sample) - 1)

        logging.info(
            "Starting UMAP: %s dimensions, %s neighbors.",
            UMAP_COMPONENTS,
            actual_neighbors,
        )

        umap_model = umap.UMAP(
            n_components=UMAP_COMPONENTS,
            n_neighbors=actual_neighbors,
            min_dist=UMAP_MIN_DIST,
            metric="cosine",
            random_state=RANDOM_SEED,
        )
        umap_data = umap_model.fit_transform(svd_data).astype(np.float32)

        np.save(UMAP_DIR / "umap_data.npy", umap_data)
        joblib.dump(umap_model, UMAP_DIR / "umap_model.joblib")

        logging.info("UMAP finished: output shape %s", umap_data.shape)

        # 4. HDBSCAN
        logging.info("Starting HDBSCAN.")

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
            core_dist_n_jobs=-1,
        )

        labels = clusterer.fit_predict(umap_data)
        probabilities = clusterer.probabilities_

        joblib.dump(clusterer, HDBSCAN_DIR / "hdbscan_model.joblib")
        write_hdbscan_outputs(sample, labels, probabilities)

        logging.info("Pipeline completed successfully.")

    except Exception:
        logging.exception("Pipeline aborted with an error.")
        raise


if __name__ == "__main__":
    main()