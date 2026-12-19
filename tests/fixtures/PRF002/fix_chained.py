from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
cols = ["v0", "v1", "v2", "v3"]

# Chained renames v0 -> v1 -> v2 -> v3 end with one column "v3"; one
# withColumnsRenamed dict renames all at once, so no rewrite is offered.
df = spark.range(10).withColumn("v0", F.lit(1))
for i in range(3):
    df = df.withColumnRenamed(f"v{i}", f"v{i + 1}")  # expect: PRF002
for i in range(3):
    df = df.withColumnRenamed(cols[i], cols[i + 1])  # expect: PRF002

# A new name with other fixed text names no other item's column: rewritten.
for c in cols:
    df = df.withColumnRenamed(c, f"{c}_old")  # expect: PRF002
