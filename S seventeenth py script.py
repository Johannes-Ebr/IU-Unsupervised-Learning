from collections import Counter, defaultdict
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
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from tqdm import tqdm


# =========================
# Constants and settings
# =========================

DB_PATH = Path(
    r"/home/joh/wsl-IU-unsupervised/arxiv_metadata_wsl.sqlite"
)

BASE_DIR = Path(r"/mnt/c/Users/johan/Desktop/ML pipeline")

TFIDF_DIR   = BASE_DIR / "1 TF-IDF"
SVD_DIR     = BASE_DIR / "2 TruncatedSVD"
UMAP_DIR    = BASE_DIR / "3 UMAP"
HDBSCAN_DIR = BASE_DIR / "4 HDBSCAN"


SAMPLE_SIZE = 200_000
READ_BATCH_SIZE = 10_000
MAX_ARTICLES_FOR_ALL_MODE = 201_000
RANDOM_SEED = 42

TFIDF_MAX_FEATURES = 100_000
TFIDF_MIN_DF = 3
SVD_COMPONENTS = 100

UMAP_COMPONENTS = 15
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0

HDBSCAN_MIN_CLUSTER_SIZE = 60
HDBSCAN_MIN_SAMPLES = 10

CATEGORY_WEIGHT = 0.63
USE_PRIMARY_CATEGORY_ONLY = False

EXAMPLE_ARTICLE_LIMIT = 1_000

PREDICT_BATCH_SIZE = 15_000   # Good for 32 GB RAM

# Cluster naming
CLUSTER_NAME_TOP_N = 8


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


def ensure_db_columns():
    """Adds the new columns if they do not yet exist."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(papers)")
        columns = {row[1] for row in cursor.fetchall()}

        if "cluster_id" not in columns:
            cursor.execute("ALTER TABLE papers ADD COLUMN cluster_id INTEGER")
        if "membership_probability" not in columns:
            cursor.execute("ALTER TABLE papers ADD COLUMN membership_probability REAL")
        if "outlier_score" not in columns:
            cursor.execute("ALTER TABLE papers ADD COLUMN outlier_score REAL")
        conn.commit()
    logging.info("DB columns checked/created (cluster_id, membership_probability, outlier_score).")


def select_random_articles():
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
            SELECT id, abstract, categories
            FROM papers
            WHERE abstract IS NOT NULL AND trim(abstract) <> ''
        """)

        with tqdm(total=total, desc="Reading database", unit="articles") as progress:
            while True:
                batch = cursor.fetchmany(READ_BATCH_SIZE)
                if not batch:
                    break

                for article_id, abstract, categories in batch:
                    item = (article_id, abstract, categories or "")
                    if rows_seen < target_size:
                        reservoir.append(item)
                    else:
                        replacement_index = random.randrange(rows_seen + 1)
                        if replacement_index < target_size:
                            reservoir[replacement_index] = item

                    rows_seen += 1

                progress.update(len(batch))

    logging.info("Sample drawn: %s articles", f"{len(reservoir):,}")
    return reservoir


def save_sample_articles(sample):
    path = TFIDF_DIR / "sample_articles.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "abstract", "categories"])
        writer.writerows(sample)

    logging.info("Sample saved: %s", path)


def generate_cluster_names(tfidf_matrix, labels, vectorizer, top_n=CLUSTER_NAME_TOP_N):
    """
    Compute top TF-IDF terms for each cluster based on the mean TF-IDF vector
    of the documents in that cluster.
    Returns: dict[int, list[str]]  (cluster_id -> top terms)
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    cluster_names = {}

    unique_labels = sorted(set(int(l) for l in labels) - {-1})

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        if mask.sum() == 0:
            continue

        # Mean TF-IDF vector of the cluster (dense 1D array)
        cluster_mean = tfidf_matrix[mask].mean(axis=0).A1

        # Top indices (highest scores)
        top_indices = cluster_mean.argsort()[-top_n:][::-1]
        top_terms = feature_names[top_indices].tolist()

        # Light filtering of very short / numeric terms
        filtered = [
            term for term in top_terms
            if len(term) > 2 and not term.replace(".", "").replace("-", "").isdigit()
        ]

        cluster_names[int(cluster_id)] = filtered[:top_n]

    return cluster_names


def write_hdbscan_outputs(sample, labels, probabilities, outlier_scores, category_lists, cluster_names=None):
    assignments_path = HDBSCAN_DIR / "hdbscan_assignments.csv"
    report_path = HDBSCAN_DIR / "cluster_report.txt"
    examples_path = HDBSCAN_DIR / "first_1000_articles_by_cluster.txt"

    with assignments_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "cluster-id", "membership_probability", "outlier_score"])

        for (article_id, _abstract, _cats), label, probability, outlier in zip(
            sample, labels, probabilities, outlier_scores
        ):
            writer.writerow([
                article_id,
                int(label),
                f"{float(probability):.6f}",
                f"{float(outlier):.6f}",
            ])

    label_counts = Counter(int(label) for label in labels)
    outlier_count = label_counts.pop(-1, 0)
    cluster_count = len(label_counts)

    cluster_categories = defaultdict(Counter)
    for cats, label in zip(category_lists, labels):
        if int(label) == -1:
            continue
        for cat in cats:
            cluster_categories[int(label)][cat] += 1

    with report_path.open("w", encoding="utf-8") as file:
        file.write(f"Articles processed: {len(sample):,}\n")
        file.write(f"Clusters found (excluding outliers): {cluster_count:,}\n")
        file.write(f"Outliers (cluster-id = -1): {outlier_count:,}\n")
        file.write(f"Category weight: {CATEGORY_WEIGHT}\n")
        file.write(f"Primary category only: {USE_PRIMARY_CATEGORY_ONLY}\n")
        file.write(f"Cluster name top terms: {CLUSTER_NAME_TOP_N}\n")
        file.write("\nArticles per cluster (+ top categories + top TF-IDF terms):\n")

        for cluster_id, count in sorted(label_counts.items()):
            top_cats = cluster_categories[cluster_id].most_common(5)
            top_str = ", ".join(f"{cat} ({n})" for cat, n in top_cats) if top_cats else "-"

            if cluster_names and cluster_id in cluster_names:
                name_str = " | ".join(cluster_names[cluster_id])
            else:
                name_str = "-"

            file.write(
                f"Cluster {cluster_id}: {count:,} articles | "
                f"Terms: {name_str} | Top categories: {top_str}\n"
            )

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

        cluster_ids = sorted(
            grouped_examples,
            key=lambda cluster_id: (cluster_id == -1, cluster_id),
        )

        for cluster_id in cluster_ids:
            if cluster_id == -1:
                heading = "OUTLIERS (cluster-id = -1)"
            else:
                heading = f"CLUSTER {cluster_id}"
                if cluster_names and cluster_id in cluster_names:
                    heading += " | " + " | ".join(cluster_names[cluster_id][:5])

            file.write("\n" + "=" * 80 + "\n")
            file.write(heading + "\n")
            file.write("=" * 80 + "\n")

            for index in grouped_examples[cluster_id]:
                article_id, abstract, cats = sample[index]

                file.write(f"id from the DB-table: {article_id}\n")
                file.write(f"cluster-id: {cluster_id}\n")
                file.write(
                    "membership_probability: "
                    f"{float(probabilities[index]):.6f}\n"
                )
                file.write(f"outlier_score: {float(outlier_scores[index]):.6f}\n")
                file.write(f"categories: {cats}\n")
                file.write("abstract-text:\n")
                file.write((abstract or "").strip() + "\n")
                file.write("-" * 80 + "\n")

    logging.info("HDBSCAN assignments saved: %s", assignments_path)
    logging.info("Cluster report saved: %s", report_path)
    logging.info("Article examples saved: %s", examples_path)


def update_db_batch(updates):
    """updates: list of (cluster_id, membership_probability, outlier_score, id)"""
    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            """
            UPDATE papers
            SET cluster_id = ?,
                membership_probability = ?,
                outlier_score = ?
            WHERE id = ?
            """,
            updates,
        )
        conn.commit()


def predict_remaining(sample_ids, vectorizer, svd, mlb, scaler, umap_model, clusterer):
    logging.info("Starting inductive assignment of the remaining articles...")

    with sqlite3.connect(DB_PATH) as conn:
        total_remaining = conn.execute("""
            SELECT COUNT(*) FROM papers
            WHERE abstract IS NOT NULL AND trim(abstract) <> ''
        """).fetchone()[0] - len(sample_ids)

    logging.info("Articles to process: %s", f"{total_remaining:,}")

    processed = 0
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            SELECT id, abstract, categories
            FROM papers
            WHERE abstract IS NOT NULL AND trim(abstract) <> ''
        """)

        with tqdm(total=total_remaining, desc="Inductive assignment") as pbar:
            while True:
                rows = cursor.fetchmany(PREDICT_BATCH_SIZE)
                if not rows:
                    break

                batch = [(aid, abstract, cats or "") for aid, abstract, cats in rows if aid not in sample_ids]
                if not batch:
                    continue

                ids = [x[0] for x in batch]
                abstracts = [x[1] for x in batch]
                raw_cats = [x[2] for x in batch]

                cat_lists = []
                for raw in raw_cats:
                    parts = raw.strip().split() if raw else []
                    if USE_PRIMARY_CATEGORY_ONLY and parts:
                        parts = [parts[0]]
                    cat_lists.append(parts)

                tfidf = vectorizer.transform(abstracts)
                svd_data = svd.transform(tfidf).astype(np.float32)

                cat_features = mlb.transform(cat_lists).astype(np.float32)
                cat_scaled = scaler.transform(cat_features) * CATEGORY_WEIGHT

                combined = np.hstack([svd_data, cat_scaled])
                umap_emb = umap_model.transform(combined).astype(np.float32)

                labels, probs = hdbscan.approximate_predict(clusterer, umap_emb)
                outlier_scores = hdbscan.approximate_predict_scores(clusterer, umap_emb)

                updates = [
                    (int(label), float(prob), float(out), aid)
                    for aid, label, prob, out in zip(ids, labels, probs, outlier_scores)
                ]
                update_db_batch(updates)

                processed += len(batch)
                pbar.update(len(batch))

    logging.info("Inductive assignment completed. %s articles updated.", f"{processed:,}")


# =========================
# Main pipeline
# =========================

def main():
    setup_logging()
    ensure_db_columns()

    try:
        logging.info("Pipeline started.")

        sample = select_random_articles()
        save_sample_articles(sample)

        abstracts = [abstract for _, abstract, _ in sample]
        raw_categories = [cats for _, _, cats in sample]

        category_lists = []
        for raw in raw_categories:
            parts = raw.strip().split() if raw else []
            if USE_PRIMARY_CATEGORY_ONLY and parts:
                parts = [parts[0]]
            category_lists.append(parts)

        mlb = MultiLabelBinarizer()
        category_features = mlb.fit_transform(category_lists).astype(np.float32)

        logging.info(
            "Categories processed: %s unique categories",
            category_features.shape[1],
        )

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

        # Scale category features and append them to the SVD features
        scaler = StandardScaler()
        category_features_scaled = scaler.fit_transform(category_features)

        # Save models
        joblib.dump(mlb, HDBSCAN_DIR / "mlb.joblib")
        joblib.dump(scaler, HDBSCAN_DIR / "category_scaler.joblib")
        logging.info("MultiLabelBinarizer and StandardScaler saved.")

        combined = np.hstack([
            svd_data,
            category_features_scaled * CATEGORY_WEIGHT,
        ])

        logging.info(
            "Combined features (SVD + categories): %s",
            combined.shape,
        )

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
        umap_data = umap_model.fit_transform(combined).astype(np.float32)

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
        outlier_scores = clusterer.outlier_scores_

        joblib.dump(clusterer, HDBSCAN_DIR / "hdbscan_model.joblib")

        # Generate cluster names from TF-IDF
        logging.info("Generating cluster names from top TF-IDF terms...")
        cluster_names = generate_cluster_names(
            tfidf_matrix, labels, vectorizer, top_n=CLUSTER_NAME_TOP_N
        )
        joblib.dump(cluster_names, HDBSCAN_DIR / "cluster_names.joblib")
        logging.info("Cluster names generated and saved (%s clusters).", len(cluster_names))

        write_hdbscan_outputs(
            sample, labels, probabilities, outlier_scores, category_lists, cluster_names
        )

        # Write sample results to DB
        logging.info("Writing sample results to the database...")
        sample_updates = [
            (int(label), float(prob), float(out), aid)
            for (aid, _, _), label, prob, out in zip(sample, labels, probabilities, outlier_scores)
        ]
        # Write in smaller batches if desired
        for i in range(0, len(sample_updates), 50_000):
            update_db_batch(sample_updates[i:i + 50_000])
        logging.info("Sample written to DB.")

        logging.info("Sample pipeline completed successfully.")

        # Interactive prompt
        print("\n" + "=" * 60)
        answer = input(
            "Do you want to inductively assign the remaining articles now? (y/n): "
        ).strip().lower()

        if answer in ("y", "yes", "j", "ja"):
            sample_ids = {aid for aid, _, _ in sample}
            predict_remaining(
                sample_ids, vectorizer, svd, mlb, scaler, umap_model, clusterer
            )
            logging.info("All done – sample + remaining articles assigned.")
        else:
            logging.info("Inductive assignment skipped. Models are saved.")

    except Exception:
        logging.exception("Pipeline aborted with an error.")
        raise


if __name__ == "__main__":
    main()