from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# One projection holds one generator: each explode needs a step of its own.
def explode_all(df, names):
    df = spark.table("raw.a")
    for name in names:
        df = df.withColumn(name, F.explode(name))
    return df


def trim_all(names):
    df = spark.table("raw.a")
    for name in names:  # one step per column where one would do
        df = df.withColumn(name, F.trim(name))  # expect: PRF001
    return df
