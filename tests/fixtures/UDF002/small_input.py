from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


@F.udf("boolean")
def ok(s):
    return s.isascii()


spark.udf.register("reg_ok", lambda s: "@" in s, "boolean")

# Rows written in the code, or capped to a few: no files to skip.
people = spark.createDataFrame([("a@b", 1), ("c", 2)], ["email", "n"])
a = people.filter(ok("email"))
b = people.where("reg_ok(email)")
c = spark.table("users").limit(20).filter(ok("email"))
held = spark.table("users").limit(20)
d = held.filter(ok("email"))


# Rows from a parameter: how many is not in the code.
def load(rows):
    df = spark.createDataFrame(rows, ["email"])
    return df.filter(ok("email"))  # expect: UDF002


def either(df: DataFrame, flag):
    small = people if flag else df
    return small.filter(ok("email"))  # expect: UDF002


# `tools.reg_ok` is a catalog function, not the one registered above.
users = spark.table("users")
e = users.filter("main.tools.reg_ok(email)")
f = users.filter("main.tools.reg_ok(email) AND reg_ok(email)")  # expect: UDF002

# A UDF made in place is named by its factory.
g = users.filter(F.udf(lambda s: s.isascii(), "boolean")("email"))  # expect: UDF002 ~"UDF F.udf(…) used"
h = users.filter(ok("email"))  # expect: UDF002 ~"UDF ok() used"
