from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
few = df.limit(10)
w = Window.partitionBy("k").orderBy("ts")
by_time = Window.orderBy("ts")

# Every row; a filter is no bound.
df.withColumn("l", F.collect_list("x").over(w))  # expect: PRF031
df.filter("x > 1").withColumn("l", F.collect_list("x").over(w))  # expect: PRF031

# A limit that leaves many rows: 100,000 of them make five billion array elements.
df.limit(100_000).withColumn("l", F.collect_list("x").over(w))  # expect: PRF031
df.limit(1001).withColumn("l", F.collect_list("x").over(by_time))  # expect: PRF031 ~"no partitionBy()"
spark.sql("SELECT collect_list(x) OVER (PARTITION BY k ORDER BY ts) FROM (SELECT * FROM events LIMIT 100000)")  # expect: PRF031

# One row per group: an array per group over all groups.
df.groupBy("k").agg(F.sum("x").alias("x")).withColumn("l", F.collect_list("x").over(Window.orderBy("k")))  # expect: PRF031[warning]

# Hand-made rows stand in for real data.
spark.createDataFrame([("a", 1, 2)], ["k", "ts", "x"]).withColumn("l", F.collect_list("x").over(w))  # expect: PRF031

# The limit comes after the window.
df.withColumn("l", F.collect_list("x").over(w)).limit(10)  # expect: PRF031
spark.sql("SELECT collect_list(x) OVER (PARTITION BY k ORDER BY ts) FROM events LIMIT 10")  # expect: PRF031

# One row read, many made of it.
words = df.limit(1).select("k", "ts", F.explode("words").alias("x"))
words.withColumn("l", F.collect_list("x").over(w))  # expect: PRF031
spark.sql("SELECT collect_list(x) OVER (ORDER BY x) FROM (SELECT explode(xs) AS x FROM (SELECT * FROM events LIMIT 1))")  # expect: PRF031

# The second window of the text runs over the table.
spark.sql(  # expect: PRF031 ~"collect_set()"
    "SELECT collect_list(x) OVER (ORDER BY ts) FROM (SELECT * FROM events LIMIT 10) "
    "UNION ALL SELECT collect_set(x) OVER (ORDER BY ts) FROM events"
)


def also_all_rows():
    runs = F.collect_list("x").over(w)  # expect: PRF031
    few.select("k", runs).show()
    df.select("k", runs).show()


def returned():
    runs = F.collect_list("x").over(w)  # expect: PRF031
    few.select("k", runs).show()
    return runs
