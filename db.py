# db.py (Connection Pooling + Bulk Insert)

import logging

import psycopg2
from psycopg2 import pool
from psycopg2.extras import execute_values, Json
from config import DB_CONFIG

connection_pool = psycopg2.pool.SimpleConnectionPool(1, 10, **DB_CONFIG)

def get_connection():
    return connection_pool.getconn()

def release_connection(conn):
    connection_pool.putconn(conn)

def insert_embeddings(records):
    conn = get_connection()
    logging.info("Inserting %s records into database...", len(records))
    cur = conn.cursor()

    # Convert metadata dict to Json adapter
    adapted_records = [
        (
            doc_id,
            filename,
            chunk_index,
            content,
            Json(metadata),  # 👈 FIX HERE
            embedding
        )
        for (doc_id, filename, chunk_index, content, metadata, embedding)
        in records
    ]

    execute_values(
        cur,
        """
        INSERT INTO v_documents
        (document_id, filename, chunk_index, content, metadata, embedding)
        VALUES %s
        """,
        adapted_records
    )

    conn.commit()
    cur.close()
    release_connection(conn)
