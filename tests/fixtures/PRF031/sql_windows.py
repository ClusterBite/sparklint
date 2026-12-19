from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

# Running array aggregates over named windows (the WINDOW clause) and literal keys.
a = spark.sql("SELECT collect_list(page) OVER w FROM events WINDOW w AS (PARTITION BY user ORDER BY ts)")  # expect: PRF031 !~"no PARTITION BY"
b = spark.sql("SELECT collect_list(v) OVER w AS vs FROM t WINDOW w AS (ORDER BY ts)")  # expect: PRF031 ~"no PARTITION BY"
c = spark.sql("SELECT collect_set(v) OVER (w) AS vs FROM t WINDOW w AS (PARTITION BY k ORDER BY ts)")  # expect: PRF031
d = df.selectExpr("collect_list(v) OVER (PARTITION BY 1 ORDER BY ts) AS vs")  # expect: PRF031 ~"no PARTITION BY"

# Not running: named whole-partition / bounded / unordered windows, undefined names.
e = spark.sql(
    "SELECT collect_list(v) OVER w FROM t WINDOW w AS (PARTITION BY k ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
)
f = spark.sql("SELECT collect_list(v) OVER w FROM t WINDOW w AS (PARTITION BY k ORDER BY ts ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)")
g = spark.sql("SELECT collect_list(v) OVER w FROM t WINDOW w AS (PARTITION BY k)")
h = spark.sql("SELECT collect_list(v) OVER w FROM t")
