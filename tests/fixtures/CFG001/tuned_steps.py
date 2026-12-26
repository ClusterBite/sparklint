"""A job that sets a value per step, times each and stores both: no comparison."""
import time

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning]
spark.conf.set("spark.sql.shuffle.partitions", "400")
start = time.time()
spark.table("orders").groupBy("id").count().write.mode("overwrite").saveAsTable("a")
print(time.time() - start)
spark.conf.set("spark.sql.shuffle.partitions", "50")
start = time.time()
spark.table("items").groupBy("id").count().write.mode("overwrite").saveAsTable("b")
print(time.time() - start)
