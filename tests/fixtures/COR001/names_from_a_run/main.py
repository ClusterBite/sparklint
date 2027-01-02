# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

def with_f():
    return customers.filter(F.col("a") == None)  # expect: COR001


def by_the_star_of_the_other_notebook():
    return customers.filter(col("a") != None)  # expect: COR001


def is_null():
    return customers.filter(F.col("a").isNull())
