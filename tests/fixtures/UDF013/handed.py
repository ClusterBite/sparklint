from functools import partial

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


df = spark.table("t")


class Rows:
    def filled(self, row):
        return len([x for x in row if x is not None])

    def one(self, row):
        return row["a"]

    def run(self):
        filled = F.udf(self.filled, "int")
        one = F.udf(self.one, "int")
        a = df.withColumn("n", filled(F.struct("*")))
        return a.withColumn("m", one(F.struct("*")))  # expect: UDF013


def weighted(weights, row):
    return max(row) * weights[0]


def first(weights, row):
    return max(weights) * row["a"]


u = F.udf(partial(weighted, [1, 2]), "double")
df.withColumn("n", u(F.struct("*")))
v = F.udf(partial(first, [1, 2]), "double")
df.withColumn("n", v(F.struct("*")))  # expect: UDF013
