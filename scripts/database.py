"""Connection settings shared by the local NBA evidence scripts."""

import os


def connect(driver):
    if driver is None:
        raise RuntimeError("Install psycopg2-binary to use the PostgreSQL evidence store.")
    url = os.getenv("NBA_RAG_DATABASE_URL")
    if url:
        return driver.connect(url)
    return driver.connect(dbname="postgres", user="john", password="", host="localhost", port=5432)
