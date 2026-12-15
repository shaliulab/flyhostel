import logging
import sqlite3
from sqlalchemy import create_engine

logger=logging.getLogger(__name__)

IF_EXISTS="replace"
# rows sent to sqlite per executemany (pandas' default, None, sends every row as one list of dicts through SQLAlchemy:
# ~48 GB and most of the time of save-human-annotations on a 12X night)
CHUNKSIZE=200_000
# sqlite page cache for the CREATE INDEX sorts (KiB, negative = size): the default 2 MB spills them to temp files
INDEX_CACHE_KIB=-1_000_000


def _sqlite_executemany(table, conn, keys, data_iter):
    """pandas to_sql method: the same rows (the tuples pandas makes, NaN already None) bound by sqlite3 directly,
    instead of a dict per row through SQLAlchemy. Same table (pandas / SQLAlchemy still create it), same values"""
    columns=", ".join('"' + key.replace('"', '""') + '"' for key in keys)
    name='"' + table.name.replace('"', '""') + '"'
    sql=f"INSERT INTO {name} ({columns}) VALUES ({', '.join('?' * len(keys))})"
    cursor=conn.connection.cursor()
    cursor.executemany(sql, data_iter)
    return cursor.rowcount


def _drop_table(engine, table_name):
    """DROP TABLE as to_sql's if_exists="replace" does, without secure_delete: conda-forge's sqlite is built with
    SQLITE_SECURE_DELETE, so every page of the old table and its indexes was zeroed and journaled (~50 s for the two
    tables of a 12X night). Only the freed pages keep their old bytes; the tables are the same"""
    with sqlite3.connect(engine.url.database) as conn:
        conn.execute("PRAGMA secure_delete = OFF;")
        conn.execute('DROP TABLE IF EXISTS "' + table_name.replace('"', '""') + '";')
    conn.close()


def _to_sql(df, table_name, engine):
    """The table pandas' to_sql(index=True, index_label="id") made (id BIGINT first, same values), without the
    index SQLAlchemy put on id (ix_<table>_id): nothing queries id, and keeping it up to date cost ~9 s per
    table of a 12X night plus ~370 MB each (item 167)"""
    if IF_EXISTS == "replace":
        _drop_table(engine, table_name)
    df.rename_axis("id").reset_index().to_sql(
        table_name, con=engine,
        if_exists=IF_EXISTS,
        index=False,
        chunksize=CHUNKSIZE, method=_sqlite_executemany,
    )


def _index_connection(dbfile):
    conn=sqlite3.connect(dbfile)
    conn.execute(f"PRAGMA cache_size = {INDEX_CACHE_KIB};")
    return conn

def write_validated_roi0(df, dbfile):
    engine = create_engine(f"sqlite:///{dbfile}")
    df["area"]=0
    table_name='ROI_0_VAL'

    print(f"Writing {df.shape[0]} rows to table {table_name} in {dbfile}")

    _to_sql(df, table_name, engine)

    # no single-column frame_number index (ROI0_val_fn, item 167): the composite one serves every query on frame_number
    logger.debug("Writing index;")
    with _index_connection(dbfile) as conn:
        cursor=conn.cursor()
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_roi_0_val_frame_index ON ROI_0_VAL (frame_number, in_frame_index);")
    return df


def write_validated_identity(df, dbfile):
    engine = create_engine(f"sqlite:///{dbfile}")

    table_name='IDENTITY_VAL'

    print(f"Writing {df.shape[0]} rows to table {table_name} in {dbfile}")

    _to_sql(df, table_name, engine)

    logger.debug("Writing index;")
    with _index_connection(dbfile) as conn:
        cursor=conn.cursor()
        # no single-column frame_number index (id_val_fn, item 167): the composite one serves every query on frame_number
        cursor.execute("CREATE INDEX id_val_lid ON IDENTITY_VAL (local_identity);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_identity_val_frame_index_identity ON IDENTITY_VAL (frame_number, in_frame_index, identity);")

    return df


def write_validated_concatenation(df_concatenation, dbfile):
    engine = create_engine(f"sqlite:///{dbfile}")
    table_name='CONCATENATION_VAL'

    logger.debug("Writing %s to %s", table_name, dbfile)

    _to_sql(df_concatenation, table_name, engine)
