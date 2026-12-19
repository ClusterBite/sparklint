from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

a = df.withColumn("rn", F.expr("row_number() OVER (ORDER BY ts)"))  # expect: PRF005
b = df.selectExpr("*", "sum(x) OVER () AS total")  # expect: PRF005
c = spark.sql("SELECT *, lag(x) OVER (ORDER BY ts) AS prev FROM events")  # expect: PRF005
d = spark.sql(  # expect: PRF005
    "SELECT k, n FROM (SELECT k, rank() OVER (ORDER BY n) AS n FROM events) GROUP BY k, n"
)

# traps: partitioned (also a named window), over grouped rows, text in a string literal
e = df.withColumn("rn", F.expr("row_number() OVER (PARTITION BY k ORDER BY ts)"))
f = spark.sql("SELECT *, rank() OVER (DISTRIBUTE BY k SORT BY ts) AS r FROM events")
g = spark.sql("SELECT k, count(*) * 100.0 / sum(count(*)) OVER () AS pct FROM events GROUP BY k")
h = spark.sql("SELECT *, rank() OVER w AS r FROM events WINDOW w AS (PARTITION BY k ORDER BY ts)")
i = spark.sql("SELECT 'OVER (ORDER BY ts)' AS s FROM events")
