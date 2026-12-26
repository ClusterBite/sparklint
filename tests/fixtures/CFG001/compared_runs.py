"""A lab: two plans side by side, nothing stored."""
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[info] later~"compares runs"
orders = spark.table("orders")
orders.join(spark.table("items"), "id").explain()
orders.groupBy("day").count().explain()
