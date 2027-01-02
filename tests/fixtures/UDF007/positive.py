from decimal import Decimal

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf
from pyspark.sql.types import (
    BooleanType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
)

spark = SparkSession.builder.getOrCreate()


@udf(IntegerType())  # expect: UDF007[warning] ~"UDF half is declared IntegerType but returns a float (`x / 2`)" help~"0.0 instead of 0"
def half(x):
    return x / 2


# One path is enough: the rows that take it are NULL.
@F.udf(returnType=DoubleType())  # expect: UDF007 ~"returns an int (`0`)"
def ratio(a, b):
    if not b:
        return 0
    return a / b


@udf("bigint")  # expect: UDF007 ~"declared LongType but returns a string"
def digits(s):
    return s.replace("-", "")


# A test is a bool, not 0 or 1.
is_adult = udf(lambda age: age >= 18, IntegerType())  # expect: UDF007 ~"UDF <lambda> is declared IntegerType but returns a bool"
flag = udf(lambda s: 1 if s else 0, BooleanType())  # expect: UDF007 ~"returns an int (`1`)"
mean = udf(lambda xs: float(sum(xs)) / len(xs) if len(xs) > 0 else 0, FloatType())  # expect: UDF007 ~"returns an int (`0`)"

# DecimalType takes Decimal only.
price = udf(lambda x: round(float(x), 2), DecimalType(10, 2))  # expect: UDF007 ~"declared DecimalType but returns a float"
price_ddl = udf(lambda x: float(x), "decimal(10, 2)")  # expect: UDF007


def score(x):
    result = 0
    if x:
        result = float(x) * 1.5
    return result


score_udf = F.udf(score, FloatType())  # expect: UDF007 ~"UDF score is declared FloatType but returns an int"
two_steps = udf("float")(score)  # expect: UDF007
spark.udf.register("score", score, "double")  # expect: UDF007
spark.udf.register("score_kw", f=score, returnType=DoubleType())  # expect: UDF007

RESULT = LongType()


# A helper of the same file, a type held in a name.
def share(x):
    return x / 100


@udf(RESULT)  # expect: UDF007 ~"UDF rounded is declared LongType"
def rounded(x):
    return round(share(x), 1)


# Nothing known about the value: the annotation says it.
@udf(DoubleType())  # expect: UDF007 ~"returns an int (`int`)"
def parsed(x) -> int:
    return parse(x)


# Arrow switched off by hand is the plain path again.
plain = udf(lambda x: 0, "double", useArrow=False)  # expect: UDF007
