# Databricks notebook source
from pyspark.sql import SparkSession

# No executor on another machine reaches a driver on localhost: a local session.
spark = (
    SparkSession.builder.appName("etl")
    .config("spark.jars.packages", "io.delta:delta-core_2.12:2.4.0")  # expect: CFG003[info]
    .config("spark.driver.host", "localhost")  # expect: CFG003[info]
    .getOrCreate()
)
