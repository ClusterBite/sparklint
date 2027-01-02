from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# The count was asserted: one row.
one = spark.read.parquet("profiles")
assert one.count() == 1
a = one.toPandas()

# Only aggregates, added to the list later.
exprs = []
for name in df.columns:
    exprs.append(F.max(name))
top = df.select(exprs)
b = top.toPandas()

# One group looked up by its key.
c = df.groupBy("k").count().filter(F.col("k") == "x").toPandas()

# Two rows.
two = spark.read.parquet("two")
assert two.count() == 2
d = two.toPandas()

# Many rows, or an assert about other rows.
many = spark.read.parquet("many")
assert many.count() == 2_000_000
d = many.toPandas()  # expect: ACT003
swapped = spark.read.parquet("a")
assert swapped.count() == 1
swapped = spark.read.parquet("b")
e = swapped.toPandas()  # expect: ACT003
f = df.groupBy("k").count().filter(F.col("count") == 1).toPandas()  # expect: ACT003
