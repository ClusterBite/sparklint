from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# The aggregates in lists held in names, filled later, and SQL items.
exprs = [F.countDistinct("a"), F.countDistinct("b"), F.countDistinct("c")]
a = df.agg(*exprs)  # expect: PRF026
b = df.select(exprs)  # expect: PRF026
more = [F.countDistinct("a"), F.countDistinct("c")]
more.append(F.countDistinct("b"))
c = df.groupBy("k").agg(*more)  # expect: PRF026
texts = ["count(DISTINCT a)", "count(DISTINCT b)", "count(DISTINCT c)"]
d = df.selectExpr(*texts)  # expect: PRF026

# Two sets of columns, or three on one path only.
same = [F.countDistinct("a"), F.countDistinct("a").alias("n"), F.countDistinct("b")]
e = df.agg(*same)
if spark.version > "3":
    some = [F.countDistinct("a"), F.countDistinct("b"), F.countDistinct("c")]
else:
    some = [F.countDistinct("a")]
g = df.agg(*some)
