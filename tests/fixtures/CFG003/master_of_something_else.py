# Databricks notebook source
from jobs import run
from pyspark.sql import SparkSession

# `master=` of another function does not name the master of this session.
run(master="local[1]")
spark = (
    SparkSession.builder.appName("a")
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.5.0")  # expect: CFG003[warning]
    .getOrCreate()
)
