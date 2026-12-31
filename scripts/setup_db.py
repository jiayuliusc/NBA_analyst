from contextlib import closing
from pathlib import Path

import psycopg2

from .database import connect


def main() -> None:
    schema_path = Path(__file__).with_name("create_nba_game_logs.sql")
    with closing(connect(psycopg2)) as conn, conn, conn.cursor() as cur:
        cur.execute(schema_path.read_text(encoding="utf-8"))
    print("Database setup complete.")


if __name__ == "__main__":
    main()
