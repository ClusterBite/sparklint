# Databricks notebook source
orders = spark.table("orders")

# COMMAND ----------

# The last expression of a cell is displayed by the notebook: used, not discarded.
orders.groupBy("region").count()

# COMMAND ----------

spark.sql("SELECT * FROM orders LIMIT 10")

# COMMAND ----------

orders.dropDuplicates(["id"])  # expect: COR007 ~'Result of orders.dropDuplicates(["id"]) is discarded'
x = 1

# COMMAND ----------

spark.table("orders")  # expect: COR007 ~"only defines a DataFrame"
orders.show()

# COMMAND ----------

if x:
    orders.select("id")  # expect: COR007

# COMMAND ----------

# A writer that never runs displays nothing useful: still reported.
orders.write.mode("overwrite")  # expect: COR007 ~"sets up a write that never runs"
