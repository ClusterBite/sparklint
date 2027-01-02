# Databricks notebook source
rows = customers.collect()


def runs_later():
    return customers.collect()  # expect: ACT002

# COMMAND ----------

# MAGIC %run "./setup" $mode="x"

# COMMAND ----------

rows = customers.collect()  # expect: ACT002
