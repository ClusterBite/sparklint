# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

# `F` comes from the setup notebook.
batch = spark.read.json(path).select(F.max(F.when(F.col("ts") > 1, 1).otherwise(2))).collect()[0][0]
first = spark.read.json(path).select(F.upper("name")).collect()[0][0]  # expect: ACT009
