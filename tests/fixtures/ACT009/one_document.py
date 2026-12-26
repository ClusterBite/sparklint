from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# One task holds a JSON document over many lines as a whole, so the driver can too.
def document():
    df = spark.read.option("multiline", "true").json("/in/one.json")
    return df.select("items").collect()[0]


# A folder, or one record per line, can hold any number of rows.
def folder():
    df = spark.read.option("multiline", "true").json("/in/many/*.json")
    return df.select("items").collect()[0]  # expect: ACT009


def lines():
    df = spark.read.json("/in/lines.json")
    return df.select("items").collect()[0]  # expect: ACT009
