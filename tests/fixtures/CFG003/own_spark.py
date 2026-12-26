# Databricks notebook source
import findspark

findspark.init()
from pyspark.sql import SparkSession

# The notebook brings its own Spark: where it was written, this starts the session.
spark = (
    SparkSession.builder.appName("etl")
    .config("spark.driver.extraClassPath", "/content/postgresql-42.2.16.jar")  # expect: CFG003[info]
    .getOrCreate()
)
