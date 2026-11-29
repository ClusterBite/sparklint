from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# Option values read as Spark reads their text: `str()` of a constant, an f-string
# whose holes are constants, `+` of texts.
CAP = 10 * 1000
df.write.option("maxRecordsPerFile", str(CAP)).parquet("/data/a")  # expect: IOD019 ~"10000 rows"
df.write.option("maxRecordsPerFile", f"{CAP}").parquet("/data/b")  # expect: IOD019 ~"10000 rows"
df.write.option("maxRecordsPerFile", "5" + "000").parquet("/data/c")  # expect: IOD019 ~"5000 rows"


# A hole holding a parameter is unknown, not a half-filled text.
def write(n):
    df.write.option("maxRecordsPerFile", f"{n}").parquet("/data/d")
