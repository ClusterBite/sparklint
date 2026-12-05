from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# SQL statements that run at once inside a loop: one job per item, like the
# DeltaTable / DataFrame writer calls.
def optimize_all(tables):
    for t in tables:
        spark.sql(f"OPTIMIZE {t}")  # expect: ACT005[info] ~"OPTIMIZE {t}"


def append_days(days):
    for d in days:
        spark.sql(f"INSERT INTO cat.db.daily SELECT * FROM cat.db.raw WHERE d = '{d}'")  # expect: ACT005[warning] ~"write"
        spark.sql(  # expect: ACT005[warning]
            f"WITH s AS (SELECT * FROM cat.db.raw WHERE d = '{d}') INSERT INTO cat.db.daily SELECT * FROM s"
        )
        spark.sql(f"DELETE FROM cat.db.staging WHERE d = '{d}'")  # expect: ACT005[info]


# Not a job per item: a catalog change, a lazy query, a catalog read, a setting.
def setup(tables):
    for t in tables:
        spark.sql(f"DROP TABLE IF EXISTS {t}")
        spark.sql(f"SELECT * FROM {t}")
        spark.sql(f"SHOW TABLES IN {t}")
        spark.sql(f"SET spark.sql.shuffle.partitions = {t}")
        spark.sql(f"EXPLAIN SELECT * FROM {t}")
