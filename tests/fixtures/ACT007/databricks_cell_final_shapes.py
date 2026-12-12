# Databricks notebook source
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
rdd = df.rdd

# COMMAND ----------

# Cell-final values are displayed, whatever the statement shape.
[spark.table(t).count() for t in ["a", "b"]]

# COMMAND ----------

rdd.count()

# COMMAND ----------

[spark.table(t).count() for t in ["a", "b"]]  # expect: ACT007
rdd.count()  # expect: ACT007
x = 1
