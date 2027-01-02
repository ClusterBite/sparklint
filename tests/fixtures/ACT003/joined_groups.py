from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
events = spark.table("events")
users = spark.table("users")
totals = events.groupBy("user_id").agg(F.sum("amount").alias("total"))
counts = users.groupBy("user_id").count()

# Every side has one row per group or distinct value: info, like one grouped frame.
both = totals.join(counts, "user_id").toPandas()  # expect: ACT003[info]
shares = totals.join(counts, "user_id", "left").withColumn("x", F.col("total") / F.col("count"))
steps = shares.orderBy("x").toPandas()  # expect: ACT003[info]
stacked = totals.select("user_id").union(users.select("user_id").distinct()).toPandas()  # expect: ACT003[info]
table = events.crosstab("day", "kind").toPandas()  # expect: ACT003[info]
stat_table = events.stat.crosstab("day", "kind").toPandas()  # expect: ACT003[info]

# One side has all its rows.
enriched = totals.join(users, "user_id").toPandas()  # expect: ACT003[warning]
listed = users.join(counts, "user_id").toPandas()  # expect: ACT003[warning]
# Two filters can leave everything.
split = events.filter("a = 1").union(events.filter("a <> 1")).toPandas()  # expect: ACT003[warning]
