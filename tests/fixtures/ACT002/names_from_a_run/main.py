# Databricks notebook source
# MAGIC %run ./setup

# COMMAND ----------

def a_frame():
    return customers.collect()  # expect: ACT002


def of_a_function():
    return read_all("x").collect()  # expect: ACT002


def with_an_underscore():
    return _private.collect()  # expect: ACT002


class Load(Job):
    def of_the_base(self):
        return self.frame.collect()  # expect: ACT002


def its_own(customers):
    return customers.collect()

# COMMAND ----------

rows = customers.collect()  # expect: ACT002
