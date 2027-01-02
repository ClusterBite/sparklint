# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

# MAGIC %run ./copy/setup

# COMMAND ----------

rows = customers.collect()
others = _private.collect()  # expect: ACT002
