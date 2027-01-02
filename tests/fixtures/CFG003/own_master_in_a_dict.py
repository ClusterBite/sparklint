# Databricks notebook source
from pyspark.sql import SparkSession

# The dict names the master, so the file starts its own session where none runs.
spark = (
    SparkSession.builder.config(map={"spark.master": "local[4]"})  # expect: CFG003[info]
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.5.0")  # expect: CFG003[info]
    .getOrCreate()
)
