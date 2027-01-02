# Databricks notebook source
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import pyspark.sql.functions as F

# COMMAND ----------

customers = spark.table("customers")
_private = spark.table("private")


def read_all(name):
    return spark.table(name)


class Job:
    def __init__(self):
        self.frame = spark.table("jobs")
