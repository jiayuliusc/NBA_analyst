from __future__ import annotations

from contextlib import closing

import psycopg2
from psycopg2.extras import execute_values

from .database import connect
from .embeddings import embed_texts, model_digest

BATCH_SIZE = 256


def embed_chunks() -> None:
    digest = model_digest()
    total = 0
    with closing(connect(psycopg2)) as conn:
        while True:
            with conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, text FROM nba_evidence_chunks
                    WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s
                    ORDER BY chunk_id LIMIT %s FOR UPDATE SKIP LOCKED
                    """,
                    (digest, BATCH_SIZE),
                )
                rows = cur.fetchall()
                if not rows:
                    break
                vectors = embed_texts([text for _, text in rows])
                execute_values(
                    cur,
                    """
                    UPDATE nba_evidence_chunks AS chunk
                    SET embedding = batch.vector::vector, embedding_model = batch.digest
                    FROM (VALUES %s) AS batch(chunk_id, vector, digest)
                    WHERE chunk.chunk_id = batch.chunk_id
                    """,
                    [(chunk_id, vector, digest) for (chunk_id, _), vector in zip(rows, vectors, strict=True)],
                    page_size=BATCH_SIZE,
                )
            total += len(rows)
            if total % (BATCH_SIZE * 8) == 0:
                print(f"Embedded {total} chunks in this run.", flush=True)
    print(f"Embedding run complete: {total} chunks updated with {digest}.")


if __name__ == "__main__":
    embed_chunks()
