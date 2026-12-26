# Databricks notebook source
from pyspark.sql import SparkSession

spark = SparkSession.builder.config("spark.ui.enabled", "true").getOrCreate()
spark.table("t").write.mode("append").saveAsTable("u")

# COMMAND ----------

# sparklint: saved by jupyter
