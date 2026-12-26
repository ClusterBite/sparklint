from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
few = df.limit(10)
w = Window.partitionBy("k").orderBy("ts")
by_time = Window.orderBy("ts")

# The query cuts the rows down first: a few short arrays.
few.withColumn("l", F.collect_list("x").over(w))
df.limit(1000).withColumn("l", F.collect_list("x").over(by_time))
df.agg(F.max("x").alias("x")).withColumn("l", F.collect_list("x").over(by_time))
df.groupBy("k").agg(F.sum("x").alias("x")).filter(F.col("k") == "a").withColumn("l", F.collect_list("x").over(w))
few.selectExpr("collect_list(x) OVER (PARTITION BY k ORDER BY ts) AS l")
few.withColumn("l", F.expr("collect_set(x) OVER (ORDER BY ts)"))
spark.sql("SELECT collect_list(x) OVER (PARTITION BY k ORDER BY ts) FROM (SELECT * FROM events LIMIT 10)")
spark.sql("WITH t AS (SELECT * FROM events LIMIT 10) SELECT collect_list(x) OVER (ORDER BY ts) FROM t")
few.createOrReplaceTempView("few")
spark.sql("SELECT array_agg(x) OVER (PARTITION BY k ORDER BY ts) FROM few")


def held():
    runs = F.collect_list("x").over(w)
    few.select("k", runs).show()


def number_not_written(n):
    df.limit(n).withColumn("l", F.collect_list("x").over(w)).show()
