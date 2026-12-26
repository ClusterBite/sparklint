from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, StringType

spark = SparkSession.builder.getOrCreate()
df = spark.table("people")
rdd = df.rdd


# A UDF takes Columns, but its body runs on Python values.
@F.udf(returnType=BooleanType())
def is_missing(x):
    return x == None


def clean(name, other):
    if name == None:
        return other
    return name


def label(row):
    return "none" if row == None else str(row)


def tagged(x):
    return x != None


class Tools:
    @staticmethod
    def known(x):
        return x != None


clean_udf = F.udf(clean, StringType())
known_udf = F.udf(Tools.known, BooleanType())
tagged_udf = F.udf("boolean")(tagged)
spark.udf.register("label", label)
a = df.select(is_missing(F.col("a")), clean_udf("a", "b"), known_udf("a"), tagged_udf("a"))
b = clean(F.col("a"), F.col("b"))
c = label(F.col("a"))


# The nearest real one: a plain helper called with Columns.
def missing(col):
    return col == None  # expect: COR001


d = df.filter(missing(F.col("a")))
