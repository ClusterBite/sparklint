from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data/events")

# Every row-multiplying generator, Python or SQL text, filtered on an older column.
a = df.select("id", "dt", F.stack(F.lit(2), "a", "b").alias("v")).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012
b = df.select("id", "dt", F.expr("explode(items) as item")).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012
c = df.selectExpr("id", "dt", "posexplode(items) AS (p, item)").cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012
d = df.withColumn("v", F.variant_explode("js")).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012

# The filter reads a generated column: nothing to push down.
e = df.select("id", F.stack(F.lit(2), "a", "b")).cache().filter(F.col("col0") > 1)
f = df.select("id", F.expr("explode(items) AS item")).cache().filter(F.col("item") > 1)
g = df.selectExpr("id", "posexplode(items) AS (p, item)").cache().filter("p = 0")
h = df.select("id", F.expr("explode(items)")).cache().filter(F.col("col") > 1)

# json_tuple yields one row per input row: no explosion to filter after.
i = df.select("id", "dt", F.json_tuple("js", "a")).cache().filter(F.col("dt") == "2026-01-01")
j = df.selectExpr("id", "dt", "json_tuple(js, 'a') AS (a)").cache().filter(F.col("dt") == "2026-01-01")
