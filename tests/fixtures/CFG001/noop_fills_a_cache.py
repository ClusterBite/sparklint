"""`noop` to fill a cache, then the write: a job."""
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"compares runs"
daily = spark.table("orders").groupBy("day").count().cache()
daily.write.format("noop").mode("overwrite").save()
daily.write.mode("overwrite").saveAsTable("daily")
