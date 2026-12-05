# Databricks notebook source
# The session already runs: spark.driver.maxResultSize set here does nothing
# (CFG003 reports it), so CFG017 stays silent.
from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.config("spark.driver.maxResultSize", "0").getOrCreate()
conf = SparkConf().set("spark.driver.maxResultSize", "0")

# COMMAND ----------

spark.conf.set("spark.driver.maxResultSize", "0")
