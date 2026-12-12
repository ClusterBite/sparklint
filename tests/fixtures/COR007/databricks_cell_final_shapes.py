# Databricks notebook source
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")

# COMMAND ----------

# A cell-final conditional, comprehension or tuple is displayed: every value in it is used.
df.filter("a > 1") if True else df

# COMMAND ----------

[spark.table(t).filter("x > 1") for t in ["a", "b"]]

# COMMAND ----------

(df.select("a"), df.select("b"))

# COMMAND ----------

[spark.table(t).filter("x > 1") for t in ["a", "b"]]  # expect: COR007
x = 1

# COMMAND ----------

# A writer that never runs displays nothing useful: still reported in any shape.
(df.write.mode("overwrite"), df.select("a"))  # expect: COR007 ~"never runs"
