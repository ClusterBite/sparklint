# Databricks notebook source
from pyspark.sql import SparkSession

# The file names its master, so it starts its own session where none runs.
spark = (
    SparkSession.builder.master("local[4]")
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.5.0")  # expect: CFG003[info]
    .getOrCreate()
)
