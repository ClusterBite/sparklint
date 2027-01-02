# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

rows = customers.collect()


def f():
    return read_all("x").collect()
