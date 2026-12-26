"""A job that logs a plan and how long it took is still a job."""
import time

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"compares runs"
start = time.time()
daily = spark.table("orders").groupBy("day").count()
daily.explain()
daily.write.mode("overwrite").saveAsTable("daily")
print("took", time.time() - start)
