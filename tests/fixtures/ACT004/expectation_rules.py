import dlt
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# Expectations take a Python dict: the rows have to come to the driver.
def get_rules(tag):
    rules = {}
    for row in spark.table("conf.rules").filter(f"tag = '{tag}'").collect():
        rules[row["name"]] = row["constraint"]
    return rules


@dlt.table
@dlt.expect_all_or_drop(get_rules("a"))
def silver():
    return dlt.read("bronze")


def other(tag):
    out = {}
    for row in spark.table("conf.rules").collect():  # expect: ACT004
        out[row["name"]] = row["constraint"]
    return out


print(other("a"))
