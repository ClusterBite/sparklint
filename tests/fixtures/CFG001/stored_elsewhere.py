"""A job that prints two plans; its write sits in a helper module."""
from pyspark.sql import SparkSession

from shared.sinks import save

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"compares runs"
daily = spark.table("orders").groupBy("day").count()
daily.explain()
big = daily.filter("count > 10")
big.explain()
save(big)
