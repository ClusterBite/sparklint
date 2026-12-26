import random

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# Sampling instead of sorting.
a = df.sample(fraction=0.01).limit(100)
b = df.where(F.rand() < 0.01)
c = df.withColumn("r", F.rand()).where("r < 0.1").orderBy("id")

# A random key that is not the leading sort key (a tie-breaker).
d = df.orderBy("day", F.rand())

# A random value mixed with a column, or a row id: not a random order.
r = df.orderBy(F.col("ts") + F.rand())
s = df.orderBy(F.monotonically_increasing_id())
t = spark.sql("SELECT * FROM events ORDER BY ts + rand()")
u = spark.sql("SELECT * FROM events ORDER BY monotonically_increasing_id()")
held = F.col("ts")
v = df.orderBy(held)

# Per-group sampling: a partitioned window, not a global sort.
w = Window.partitionBy("user_id").orderBy(F.rand())
e = df.withColumn("rn", F.row_number().over(w)).where("rn <= 3")

# Per-partition shuffles are not global sorts.
f = df.sortWithinPartitions(F.rand())
g = spark.sql("SELECT * FROM events DISTRIBUTE BY rand()")
h = spark.sql("SELECT * FROM events SORT BY rand()")

# SQL window specs, strings and comments.
i = spark.sql("SELECT *, row_number() OVER (PARTITION BY k ORDER BY rand()) AS rn FROM t")
j = spark.sql("SELECT 'ORDER BY rand()' AS note FROM t ORDER BY id")
k = spark.sql("SELECT a FROM t -- ORDER BY rand()\n")
m = spark.sql("SELECT * FROM t ORDER BY random_score DESC")

# Row-bounded or driver-built frames: sorting a few rows is cheap.
o = df.limit(100).orderBy(F.rand())
small = spark.createDataFrame([(1,), (2,)], ["x"])
q = small.sort(F.rand())

# A cap right on the sort: Spark plans it as a top-K (n rows kept per task), no
# global sort.
cap1 = df.orderBy(F.rand()).limit(100)
cap2 = df.sort(F.rand(), "id").limit(n=10)
cap3 = df.orderBy(F.rand()).first()
cap4 = df.orderBy(F.rand()).head(5)
cap5 = df.orderBy(F.rand()).take(5)
cap6 = spark.sql("SELECT * FROM events ORDER BY rand() LIMIT 10")
cap7 = spark.sql("SELECT * FROM events ORDER BY uuid() LIMIT 10 OFFSET 5")
cap8 = spark.sql("WITH s AS (SELECT * FROM events ORDER BY rand() LIMIT 50) SELECT * FROM s")

# Not Spark: pandas, plain Python, user classes.
pdf = pd.DataFrame({"x": [3, 1, 2]})
n = pdf.sort_values("x")
items = [3, 1, 2]
items.sort(key=lambda _: random.random())


class Deck:
    def sort(self, key):
        return key


Deck().sort(F.rand())

df.orderBy(F.rand()).limit(10)  # noqa: PRF027
