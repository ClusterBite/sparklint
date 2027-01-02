import hashlib
import json

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()
df = spark.table("features")

# The function computes on every column: there is none to leave out.
filled = udf(lambda row: len([x for x in row if x is not None]), "int")
a = df.withColumn("n", filled(F.struct([df[x] for x in df.columns])))


def log_likelihood(*row):
    x = np.array(row)
    return float(x.sum())


b = df.withColumn("ll", F.udf(log_likelihood, "double")(*df.columns))


@udf("double")
def total(scale, row):
    out = 0.0
    values = row.asDict()
    for name, v in values.items():
        out += v * scale
    return out


c = df.withColumn("t", total(F.lit(2), F.struct("*")))
d = df.withColumn("t", total(F.lit(2), row=F.struct("*")))


@udf("double")
def largest(*xs):
    return max(xs)


e = df.withColumn("m", largest(*df.columns))


@udf("int")
def zeros(row):
    n = 0
    for i in range(len(row)):
        n += row[i] == 0
    return n


f = df.withColumn("z", zeros(F.struct("*")))


# Traps. It reads two named columns, and loops over something else.
@udf("double")
def two(row):
    return sum(x for x in [row["a"], row.b])


g = df.withColumn("s", two(F.struct("*")))  # expect: UDF013


@udf("double")
def one(row):
    if len(row) == 0:
        return None
    return row.a


h = df.withColumn("s", one(F.struct("*")))  # expect: UDF013


# The loop is over the other argument.
@udf("double")
def weighted(weights, row):
    return sum(w * row.a for w in weights)


i = df.withColumn("s", weighted(F.col("ws"), F.struct("*")))  # expect: UDF013


# A hash or JSON of the whole row has a built-in.
@udf("string")
def row_hash(row):
    return hashlib.md5("|".join(str(x) for x in row).encode()).hexdigest()


@udf("string")
def row_json(*xs):
    return json.dumps([x for x in xs])


j = df.withColumn("h", row_hash(F.struct("*")))  # expect: UDF013
k = df.withColumn("h", row_json(*df.columns))  # expect: UDF013

# One of the two functions reads one column only.
if spark.conf.get("x") == "1":
    either = udf(lambda row: max(row), "double")
else:
    either = udf(lambda row: row.a, "double")
m = df.withColumn("s", either(F.struct("*")))  # expect: UDF013
