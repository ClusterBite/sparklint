from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data")
cols = get_cols()
# A constant old name: only the first iteration renames, so no dict rewrite.
for c in cols:
    df = df.withColumnRenamed("value", f"value_{c}")  # expect: PRF002
for old, new in pairs:
    df = df.withColumnRenamed(old, new)  # expect: PRF002
