from functools import reduce
import functools
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
cols = [r.name for r in spark.table("meta").collect()]
import pandas as pd

pdf = pd.DataFrame({"a": [1]})
# pandas frame carried: not Spark.
out = reduce(lambda acc, c: acc.drop(columns=[c]), cols, pdf)
# Steps that keep the columns or the values: not a column step.
out = reduce(lambda acc, c: acc.alias(c), cols, df)
out = reduce(lambda acc, c: acc.filter(F.col(c).isNotNull()), cols, df)
# The lambda does not chain on its accumulator.
outs = reduce(lambda acc, c: df.drop(c), cols, df)
# Not functools.reduce.
def reduce2(f, xs, init):
    return init
out = reduce2(lambda acc, c: acc.drop(c), cols, df)
