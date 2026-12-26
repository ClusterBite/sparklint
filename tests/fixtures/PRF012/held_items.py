from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("orders")

# The exploded column in a held list, a dict, SQL items held in a list.
cols = ["id", "dt", F.explode("items").alias("item")]
a = df.select(*cols).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012
b = df.withColumns({"item": F.explode("items")}).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012
texts = ["id", "dt", "explode(items) AS item"]
c = df.selectExpr(*texts).cache().filter(F.col("dt") == "2026-01-01")  # expect: PRF012

# The filter reads the exploded column.
d = df.select(*cols).cache().filter(F.col("item") > 1)
e = df.withColumns({"item": F.explode("items")}).cache().filter(F.col("item") > 1)
g = df.selectExpr(*texts).cache().filter("item > 1")
# Exploded on one path only.
if spark.version > "3":
    some = ["id", F.explode("items").alias("item")]
else:
    some = ["id", "dt"]
h = df.select(*some).cache().filter(F.col("dt") == "2026-01-01")
