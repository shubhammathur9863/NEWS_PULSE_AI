
"""
Export a read-only dashboard snapshot from the research SQLite database.

Includes previously generated sentiment predictions.
Does not run model inference or require GPU.

No full article text, token lists or credentials are exported.
"""

from pathlib import Path
import csv
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "Database" / "news_pulse.db"

DEST = ROOT / "Dashboard" / "news_dashboard.db"


def pick(row, *names, default=None):

    for name in names:
        value = row.get(name)

        if value is not None and str(value).strip():
            return value

    return default


def records(conn, table):

    if table not in {
        "articles",
        "article_content",
        "article_summary",
        "article_sentiment"
    }:
        raise ValueError("Unexpected table")

    return [
        dict(row)
        for row in conn.execute(f'SELECT * FROM "{table}"')
    ]


def raw_record_count(root):

    files = sorted(
        (root / "Data" / "raw").glob("news_raw_*.csv")
    )

    if not files:
        return None

    try:

        with files[-1].open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            return sum(1 for _ in csv.DictReader(file))

    except (OSError, UnicodeError, csv.Error):
        return None


def export_dashboard(
    source=SOURCE,
    destination=DEST,
    root=ROOT
):

    source, destination, root = map(
        Path,
        (source, destination, root)
    )

    if not source.is_file():
        raise FileNotFoundError(
            f"Research database not found: {source}"
        )

    if source.resolve() == destination.resolve():
        raise ValueError(
            "Never overwrite the research database."
        )

    # Read the research database without modifying it

    with closing(
        sqlite3.connect(
            source.resolve().as_uri() + "?mode=ro",
            uri=True
        )
    ) as src:

        src.row_factory = sqlite3.Row

        src.execute("BEGIN")

        articles = records(src, "articles")

        content = records(src, "article_content")

        summaries = records(src, "article_summary")

        sentiments = records(src, "article_sentiment")

        weather = [
            tuple(row)
            for row in src.execute("""
                SELECT
                    snapshot_date,
                    city,
                    temperature,
                    weather_condition,
                    aqi,
                    air_quality
                FROM weather_aqi
                ORDER BY snapshot_date, city
            """)
        ]

    if not articles or not summaries or not weather:

        raise ValueError(
            "Required source tables are empty."
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create temporary deployment database

    with tempfile.TemporaryDirectory(
        dir=destination.parent
    ) as temp_dir:

        staged = Path(temp_dir) / destination.name

        with closing(sqlite3.connect(staged)) as db:

            db.execute("PRAGMA foreign_keys = ON")

            # Create deployment database tables

            db.executescript("""

                CREATE TABLE articles (
                    article_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    url TEXT,
                    domain TEXT,
                    language TEXT,
                    source_country TEXT,
                    seen_date TEXT
                );

                CREATE TABLE article_content (
                    article_id INTEGER PRIMARY KEY
                        REFERENCES articles(article_id),
                    extraction_status TEXT,
                    http_status INTEGER,
                    word_count INTEGER,
                    paragraph_count INTEGER
                );

                CREATE TABLE article_summary (
                    article_id INTEGER PRIMARY KEY
                        REFERENCES articles(article_id),
                    summary_original TEXT,
                    summary_english TEXT,
                    model_name TEXT,
                    processed_at TEXT
                );

                CREATE TABLE article_sentiment (
                    article_id INTEGER PRIMARY KEY
                        REFERENCES articles(article_id),
                    negative_score REAL,
                    neutral_score REAL,
                    positive_score REAL,
                    sentiment_label TEXT,
                    confidence_score REAL,
                    chunk_count INTEGER,
                    model_name TEXT,
                    processed_at TEXT
                );

                CREATE TABLE weather_aqi (
                    snapshot_date TEXT NOT NULL,
                    city TEXT NOT NULL,
                    temperature TEXT,
                    weather_condition TEXT,
                    aqi TEXT,
                    air_quality TEXT,
                    PRIMARY KEY (snapshot_date, city)
                );

                CREATE TABLE snapshot_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE INDEX idx_articles_language
                ON articles(language);

                CREATE INDEX idx_articles_domain
                ON articles(domain);

            """)

            # Insert article metadata

            db.executemany(
                "INSERT INTO articles VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        r["article_id"],
                        pick(
                            r,
                            "corrected_title",
                            "title",
                            default="Untitled article"
                        ),
                        pick(r, "url", "article_url"),
                        pick(r, "domain", "publisher"),
                        pick(r, "language", "language_code"),
                        pick(
                            r,
                            "sourcecountry",
                            "source_country",
                            "country"
                        ),
                        pick(
                            r,
                            "seendate",
                            "seen_date",
                            "published_at",
                            "published_date",
                            "date"
                        )
                    )
                    for r in articles
                ]
            )

            # Insert article extraction statistics

            db.executemany(
                "INSERT INTO article_content VALUES (?,?,?,?,?)",
                [
                    (
                        r["article_id"],
                        pick(r, "extraction_status"),
                        pick(r, "http_status"),
                        pick(r, "word_count"),
                        pick(r, "paragraph_count")
                    )
                    for r in content
                ]
            )

            # Insert bilingual AI summaries

            db.executemany(
                "INSERT INTO article_summary VALUES (?,?,?,?,?)",
                [
                    (
                        r["article_id"],
                        pick(
                            r,
                            "summary_original",
                            "original_summary"
                        ),
                        pick(
                            r,
                            "summary_english",
                            "english_summary"
                        ),
                        pick(
                            r,
                            "model_name",
                            "summary_model",
                            "model",
                            "summarization_model"
                        ),
                        pick(
                            r,
                            "processed_at",
                            "generated_at",
                            "summarized_at",
                            "created_at",
                            "updated_at"
                        )
                    )
                    for r in summaries
                ]
            )

            # Insert previously generated sentiment results

            db.executemany(
                """
                INSERT INTO article_sentiment
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        r["article_id"],
                        r["negative_score"],
                        r["neutral_score"],
                        r["positive_score"],
                        r["sentiment_label"],
                        r["confidence_score"],
                        r["chunk_count"],
                        r["model_name"],
                        r["processed_at"]
                    )
                    for r in sentiments
                ]
            )

            # Insert weather and AQI records

            db.executemany(
                "INSERT INTO weather_aqi VALUES (?,?,?,?,?,?)",
                weather
            )

            # Store snapshot information

            raw_count = raw_record_count(root)

            db.executemany(
                "INSERT INTO snapshot_metadata VALUES (?,?)",
                [
                    (
                        "exported_at_utc",
                        datetime.now(timezone.utc).isoformat()
                    ),
                    (
                        "latest_raw_csv_records",
                        str(raw_count)
                        if raw_count is not None else ""
                    ),
                    (
                        "mode",
                        "historical_snapshot"
                    )
                ]
            )

            # Validate exported record counts

            expected_counts = {
                "articles": len(articles),
                "article_content": len(content),
                "article_summary": len(summaries),
                "article_sentiment": len(sentiments),
                "weather_aqi": len(weather)
            }

            counts = {
                table: db.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
                for table in expected_counts
            }

            if counts != expected_counts:

                raise ValueError(
                    "Export count validation failed."
                )

            # Verify English summaries

            if not db.execute("""
                SELECT 1
                FROM article_summary
                WHERE TRIM(COALESCE(summary_english, '')) != ''
                LIMIT 1
            """).fetchone():

                raise ValueError(
                    "No recognised English summary values."
                )

            # Validate sentiment scores and labels

            invalid_sentiment = db.execute("""
                SELECT COUNT(*)
                FROM article_sentiment

                WHERE negative_score IS NULL
                   OR neutral_score IS NULL
                   OR positive_score IS NULL
                   OR confidence_score IS NULL

                   OR negative_score NOT BETWEEN 0 AND 1
                   OR neutral_score NOT BETWEEN 0 AND 1
                   OR positive_score NOT BETWEEN 0 AND 1
                   OR confidence_score NOT BETWEEN 0 AND 1

                   OR ABS(
                       negative_score +
                       neutral_score +
                       positive_score - 1
                   ) > 0.005

                   OR LOWER(
                       TRIM(COALESCE(sentiment_label, ''))
                   ) NOT IN (
                       'positive',
                       'negative',
                       'neutral'
                   )
            """).fetchone()[0]

            if invalid_sentiment:

                raise ValueError(
                    f"Invalid sentiment records: {invalid_sentiment}"
                )

            # Foreign-key validation

            if db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall():

                raise ValueError(
                    "Foreign-key validation failed."
                )

            db.commit()

            # Database integrity validation

            if db.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0] != "ok":

                raise ValueError(
                    "SQLite integrity check failed."
                )

        # Replace previous dashboard database

        staged.replace(destination)

    return counts


if __name__ == "__main__":

    counts = export_dashboard()

    print("Dashboard snapshot exported successfully!")

    print("\nDatabase Location:", DEST)

    print("\nExported Records:")

    for table, count in counts.items():

        print(f"{table}: {count} records")

    print("\nOriginal research database was not modified.")
