# A later value the setting can't take fails when it is read: it sets nothing back.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.databricks.io.cache.enabled", "false")  # expect: CFG010 !~"Set back"
spark.conf.set("spark.databricks.io.cache.enabled", "nope")
