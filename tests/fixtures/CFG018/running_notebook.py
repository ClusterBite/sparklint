# Databricks notebook source
# The session already runs: launch-time compression keys written here do nothing
# (CFG003 reports them), so CFG018 stays silent on them.
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .config("spark.shuffle.compress", "false")
    .config("spark.broadcast.compress", "false")
    .getOrCreate()
)

# COMMAND ----------

spark.conf.set("spark.shuffle.compress", "false")
# The SQL key is a session setting: it takes effect.
spark.conf.set("spark.sql.inMemoryColumnarStorage.compressed", "false")  # expect: CFG018
