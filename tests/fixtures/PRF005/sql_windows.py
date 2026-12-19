from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# Named windows are read from the query's WINDOW clause.
a = spark.sql("SELECT *, row_number() OVER w AS rn FROM events WINDOW w AS (ORDER BY ts)")  # expect: PRF005 ~"without PARTITION BY"
b = spark.sql("SELECT *, rank() OVER (w) AS r FROM events WINDOW w AS (ORDER BY ts)")  # expect: PRF005
c = spark.sql(  # expect: PRF005
    "SELECT *, rank() OVER w2 AS r FROM events WINDOW w1 AS (ORDER BY ts), w2 AS w1"
)
# Literal partition keys put every row in one group.
d = spark.sql("SELECT *, row_number() OVER (PARTITION BY 1 ORDER BY ts) AS rn FROM events")  # expect: PRF005
e = df.selectExpr("*", "rank() OVER (PARTITION BY 'x' ORDER BY ts) AS r")  # expect: PRF005
f = df.withColumn("rn", F.expr("row_number() OVER (PARTITION BY NULL ORDER BY ts)"))  # expect: PRF005
g = spark.sql("SELECT *, rank() OVER w AS r FROM events WINDOW w AS (PARTITION BY 1 ORDER BY ts)")  # expect: PRF005

# traps: partitioned named windows, undefined or cyclic names, a definition of
# another query block, a key mixed with a literal, expressions, CLUSTER BY,
# a named window over grouped rows
h = spark.sql("SELECT *, rank() OVER (w) AS r FROM events WINDOW w AS (PARTITION BY k ORDER BY ts)")
i = spark.sql("SELECT *, rank() OVER w2 AS r FROM events WINDOW w1 AS (PARTITION BY k), w2 AS w1")
j = spark.sql("SELECT *, rank() OVER w AS r FROM events")
k = spark.sql("SELECT *, rank() OVER w2 AS r FROM events WINDOW w1 AS w2, w2 AS w1")
m = spark.sql(
    "SELECT * FROM (SELECT rank() OVER w AS r FROM events) WINDOW w AS (ORDER BY ts)"
)
n = spark.sql("SELECT *, rank() OVER (PARTITION BY 'x', k ORDER BY ts) AS r FROM events")
o = spark.sql("SELECT *, rank() OVER (PARTITION BY k + 1 ORDER BY ts) AS r FROM events")
p = spark.sql("SELECT *, sum(x) OVER (CLUSTER BY k) AS s FROM events")
q = spark.sql(
    "SELECT k, sum(count(*)) OVER w AS total FROM events GROUP BY k WINDOW w AS ()"
)
