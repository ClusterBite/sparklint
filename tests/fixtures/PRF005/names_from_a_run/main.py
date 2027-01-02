# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

def numbered():
    return customers.withColumn("n", F.row_number().over(Window.orderBy("a")))  # expect: PRF005


def by_the_star_of_the_other_notebook():
    return customers.withColumn("n", row_number().over(Window.orderBy("a")))  # expect: PRF005


def in_groups():
    return customers.withColumn("n", row_number().over(Window.partitionBy("b").orderBy("a")))
