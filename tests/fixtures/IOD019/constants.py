from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# Writer caps held in constants are read like the session key's value.
CAP = 10 * 1000
df.write.option("maxRecordsPerFile", CAP).parquet("/data/a")  # expect: IOD019 ~"10000 rows"

if spark.conf.get("spark.app.name") == "nightly":
    BATCH = 5000
else:
    BATCH = 5000
df.write.option("maxRecordsPerFile", BATCH).parquet("/data/b")  # expect: IOD019 ~"5000 rows"

# Branches that disagree: the cap is unknown, not reported.
if spark.conf.get("spark.app.name") == "nightly":
    MIXED = 5000
else:
    MIXED = 5_000_000
df.write.option("maxRecordsPerFile", MIXED).parquet("/data/c")

# A flag or a float is not a row count.
df.write.option("maxRecordsPerFile", True).parquet("/data/d")
df.write.option("maxRecordsPerFile", 10000.0).parquet("/data/e")

# Large computed caps are fine.
BIG = 10 * 1_000_000
df.write.option("maxRecordsPerFile", BIG).parquet("/data/f")
