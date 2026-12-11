import argparse
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg2
from psycopg2.extras import RealDictCursor
from src.db_loader import get_db_config


def main():
    parser = argparse.ArgumentParser(description="Inspect or purge stale low-priority alerts (dry-run by default).")
    parser.add_argument(
        "--confirm-delete",
        action="store_true",
        help="Actually delete matching stale rows. Without this flag, runs in read-only dry-run mode.",
    )
    args = parser.parse_args()

    conn = psycopg2.connect(**get_db_config())
    cur = conn.cursor(cursor_factory=RealDictCursor)
    cur.execute("SELECT count(*) as total FROM high_impact_alerts")
    print("Total high_impact_alerts before:", cur.fetchone()["total"])

    cur.execute("""
        SELECT impact_scope, category, count(*) as cnt
        FROM high_impact_alerts
        GROUP BY impact_scope, category
        ORDER BY cnt DESC
    """)
    for row in cur.fetchall():
        print(row)

    cur.execute("""
        SELECT count(*) as stale_cnt FROM high_impact_alerts
        WHERE category IN ('فن', 'أخرى', 'رياضة')
           OR (alert_reason LIKE '%2 مواقع%' AND impact_scope = 'محلي')
    """)
    stale_cnt = cur.fetchone()["stale_cnt"]
    print("Stale low-priority/soft alerts matching criteria:", stale_cnt)

    if not args.confirm_delete:
        print("Dry-run mode: no rows deleted. Pass --confirm-delete to execute deletion.")
        conn.close()
        return

    cur.execute("""
        DELETE FROM high_impact_alerts
        WHERE category IN ('فن', 'أخرى', 'رياضة')
           OR (alert_reason LIKE '%2 مواقع%' AND impact_scope = 'محلي');
    """)
    conn.commit()
    print(f"Deleted {cur.rowcount} stale alert rows.")

    cur.execute("SELECT count(*) as total FROM high_impact_alerts")
    print("Total high_impact_alerts after:", cur.fetchone()["total"])

    conn.close()


if __name__ == "__main__":
    main()
