# Databricks notebook source
import os

from pyspark.sql import SparkSession

# The other path runs on the cluster's session.
builder = SparkSession.builder.appName("etl").config("spark.executor.memory", "8g")  # expect: CFG003[warning]
if os.environ.get("LOCAL"):
    builder = builder.config("spark.driver.host", "localhost")  # expect: CFG003[warning]
spark = builder.getOrCreate()
