from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import arrow_udf, udf

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")


def is_ok(s):
    return s.startswith("a") and len(s) > 3


# The message names the UDF, not the factory that made it.
ok = udf("boolean")(is_ok)
df.filter(ok(F.col("x"))).show()  # expect: UDF002 ~"UDF ok() used"

boolean_udf = F.udf(returnType="boolean")
held = boolean_udf(is_ok)
df.filter(held(F.col("x"))).show()  # expect: UDF002 ~"UDF held() used"


@boolean_udf
def dec(s):
    return is_ok(s)


df.filter(dec(F.col("x"))).show()  # expect: UDF002 ~"UDF dec() used"


@arrow_udf("boolean")
def arrow(v):
    return v


df.filter(arrow(F.col("x"))).show()  # expect: UDF002 ~"UDF arrow() used"


def with_udf(frame: DataFrame, fn):
    made = udf("boolean")(fn)
    return frame.filter(made(F.col("x")))  # expect: UDF002 ~"UDF made() used"


# A function that is a parameter: still a UDF.
def with_direct(frame: DataFrame, fn):
    made = udf(fn)
    return frame.filter(made(F.col("x")))  # expect: UDF002 ~"UDF made() used"
