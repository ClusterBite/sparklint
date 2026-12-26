"""Adaptive execution off and on again around one step, plans printed, both steps stored."""
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")  # expect: CFG002[warning] !~"compares runs"
spark.conf.set("spark.sql.adaptive.enabled", "false")
a = spark.table("orders").groupBy("id").count()
a.explain()
a.write.mode("overwrite").saveAsTable("a")
spark.conf.set("spark.sql.adaptive.enabled", "true")
b = spark.table("items").groupBy("id").count()
b.explain()
b.write.mode("overwrite").saveAsTable("b")
