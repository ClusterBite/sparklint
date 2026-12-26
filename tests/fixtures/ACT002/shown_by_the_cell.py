# Databricks notebook source
query = dbutils.widgets.get("query")
df = spark.sql(query)

# COMMAND ----------

# The cell shows the rows: all of them come to the driver.
df.collect()  # expect: ACT002

# COMMAND ----------

df.collect()
print("done")
