# Databricks notebook source
from pyspark.sql import SparkSession

# COMMAND ----------

# The notebook session: the reads move to it.
v = sc.version  # expect: DBX001


def report(spark):
    # `spark` is a parameter of unknown type here: no rewrite onto it
    return sc.version  # expect: DBX001


def typed(spark: SparkSession):
    return sc.appName  # expect: DBX001


# COMMAND ----------

spark = {"env": "dev"}
# `spark` now holds a dict: no rewrite
name = sc.appName  # expect: DBX001
