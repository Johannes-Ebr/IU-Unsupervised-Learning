import sqlite3

DB_PATH = r"C:\Users\johan\Desktop\Unsupervised\in DB umgewandelt\arxiv_metadata.sqlite"

# 1. Establish connection ("with" closes the DB automatically at the end)
with sqlite3.connect(DB_PATH) as conn:
    cursor = conn.cursor()

    # 2. First find all table names (in case you don't know them yet)
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    print("Tables found:", tables)

    # 3. Execute PRAGMA for each found table
    for table in tables:
        print(f"\n--- Structure of table: {table} ---")
        cursor.execute(f"PRAGMA table_info({table});")
        columns = cursor.fetchall()

        print(f"Number of columns: {len(columns)}")
        
        # Format output (cid, name, type, notnull, dflt_value, pk)
        for column in columns:
            cid, name, data_type, notnull, default, pk = column
            print(f"  [{cid}] {name} ({data_type}) | PK: {pk}")