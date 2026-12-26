# Databricks notebook source
!pip install pyspark pytest
# COMMAND ----------
from pyspark.sql import SparkSession

# `dbutils` exists on Databricks only: whatever is installed, its session runs already.
env = dbutils.widgets.get("env")
spark = SparkSession.builder.config("spark.executor.memory", "8g").getOrCreate()  # expect: CFG003[warning]
