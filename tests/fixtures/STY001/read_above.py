# Databricks notebook source
one = f.lit(1)

# COMMAND ----------

# `f` is also read above: no rename, it would leave that one behind
import pyspark.sql.functions as f  # expect: STY001

two = f.lit(2)
