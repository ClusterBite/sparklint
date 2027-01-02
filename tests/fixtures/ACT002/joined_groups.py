from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
events = spark.table("events")
users = spark.table("users")
totals = events.groupBy("user_id").agg(F.sum("amount").alias("total"))
counts = users.groupBy("user_id").count()

rows = totals.join(counts, "user_id").collect()  # expect: ACT002[info]
table = events.crosstab("day", "kind").collect()  # expect: ACT002[info]
listed = users.join(counts, "user_id").collect()  # expect: ACT002[warning]
