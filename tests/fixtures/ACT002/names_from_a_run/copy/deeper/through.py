# Databricks notebook source
%run ../all

# COMMAND ----------

rows = customers.collect()  # expect: ACT002
