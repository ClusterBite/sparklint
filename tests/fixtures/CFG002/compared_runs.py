"""A benchmark: every run goes to the sink that drops its rows."""
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")  # expect: CFG002[info] later~"compares runs"
joined = spark.table("orders").join(spark.table("items"), "id")
joined.write.format("noop").mode("overwrite").save()
