from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
cols = ["v0", "v1", "v2", "v3"]

# Each iteration reads the previous iteration's column through the same list: one
# withColumns dict would read the input frame instead, so no rewrite is offered.
df = spark.range(10).withColumn("v0", F.lit(1))
for i in range(1, 4):
    df = df.withColumn(cols[i], F.col(cols[i - 1]) + 1)  # expect: PRF001

# A column read through SQL text built from another item's name: no rewrite either.
df = spark.range(10).withColumn("c0", F.lit(1))
for i in range(1, 4):
    df = df.withColumn(f"c{i}", F.expr(f"c{i - 1} + 1"))  # expect: PRF001

# Reading the item's own input column into a new name is independent: rewritten.
df = spark.range(10).withColumn("v0", F.lit(1))
for c in cols:
    df = df.withColumn(f"{c}_x", F.col(c) * 2)  # expect: PRF001
