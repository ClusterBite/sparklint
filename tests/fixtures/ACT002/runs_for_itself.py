import time

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


def run(query):
    df = spark.sql(query)
    df.collect()


def kept(query):
    return spark.sql(query).collect()  # expect: ACT002


start = time.time()
spark.table("big").collect()
print(time.time() - start)
spark.table("big").collect()  # expect: ACT002
