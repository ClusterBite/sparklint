# Databricks notebook source
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder.appName("a")
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.5.0")  # expect: CFG003[warning]
    .getOrCreate()
)
