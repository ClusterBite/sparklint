# Databricks notebook source
# MAGIC %run "./My notebooks/main"

# COMMAND ----------

more = customers.collect()  # expect: ACT002
