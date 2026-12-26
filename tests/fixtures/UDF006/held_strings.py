import html
import re

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()

# Items and slices of strings are strings: StringType is right.
surname = udf(lambda x: x.split(",")[0])
city = udf(lambda x: x.split(", ")[1].split("-")[0])
short = udf(lambda x: x.strip()[:3])
tidy = udf(lambda x: re.sub(r"\s+", " ", x))
plain = udf(lambda x: html.unescape(x))


@udf
def day(x):
    parts = x.split("-")
    return parts[2]


# The value a name holds, on every path.
@udf
def upper(x):
    out = x.upper()
    return out


def title(x):
    out = ""
    for word in x.split(" "):
        out = out + word[0:1].upper() + word[1:] + " "
    return out


# A same-file function that returns a string.
titled = udf(lambda x: title(x))


# The list itself, an item of an unknown value, a path nobody can follow.
words = udf(lambda x: x.split(","))  # expect: UDF006[warning]
first = udf(lambda x: x[0])  # expect: UDF006[info]


@udf  # expect: UDF006[info]
def either(x):
    out = "a"
    if x:
        out = lookup(x)
    return out


@udf  # expect: UDF006[warning]
def code(x):
    out = -1
    if x:
        out = lookup(x)
    return out


def half(x):
    return x / 2


halved = udf(lambda x: half(x))  # expect: UDF006[warning]


# The name holds what the decorator made of the function (here a pandas UDF whose
# import is in another notebook), not the function.
@pandas_udf_from_setup("long")
def add_one(s) -> int:
    return s + 1


spark.udf.register("add_one", add_one)
