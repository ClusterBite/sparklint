from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
events = spark.table("events")
users = spark.table("users")
totals = events.groupBy("user_id").agg(F.sum("amount").alias("total"))
counts = users.groupBy("user_id").count()

totals.join(counts, "user_id").coalesce(1).write.parquet("/a")  # expect: IOD003[info]
totals.join(users, "user_id").coalesce(1).write.parquet("/b")  # expect: IOD003[warning]
