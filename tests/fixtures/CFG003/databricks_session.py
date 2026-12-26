# Databricks notebook source
from pyspark.sql import SparkSession

# Nothing here says that the notebook brings a Spark of its own: Databricks' session runs.
spark = (
    SparkSession.builder.appName("etl")
    .config("spark.jars.packages", "io.delta:delta-core_2.12:2.4.0")  # expect: CFG003[warning]
    .config("spark.driver.host", "192.0.2.4")  # expect: CFG003[warning]
    .getOrCreate()
)
