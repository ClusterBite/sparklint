from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
small = spark.createDataFrame([(1,), (2,)], ["a"])
big = spark.read.table("t")

# The frame under the RDD handle, held in a name: reported without a fix.
held = big.rdd
e1 = held.isEmpty()  # expect: ACT006 ~"use big.isEmpty()"


def either(cond):
    r = big.rdd if cond else big.select("a").rdd
    return r.isEmpty()  # expect: ACT006


# Not reported: a frame that fits the driver (ACT011 agrees), a parameter.
e2 = small.rdd.isEmpty()
small_held = small.rdd
e3 = small_held.isEmpty()


def param(r):
    return r.isEmpty()
