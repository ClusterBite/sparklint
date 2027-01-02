from decimal import Decimal

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf
from pyspark.sql.types import *

spark = SparkSession.builder.getOrCreate()


# The declared type is the returned one.
@udf(DoubleType())
def ratio(a, b):
    if not b:
        return 0.0
    return a / b


@udf(IntegerType())
def half(x):
    return x // 2


@udf("int")
def whole(x):
    if x is None:
        return None
    return round(x)


is_adult = udf(lambda age: age >= 18, BooleanType())
price = udf(lambda x: Decimal(x) / 3, DecimalType(10, 2))

# Every value has a string form.
label = udf(lambda x: x * 2, StringType())

# Not known: the parameter's type, another library's result, a sum of unknown items.
same = udf(lambda x: x, IntegerType())
doubled = udf(lambda x: x * 2, DoubleType())
mean = udf(lambda xs: np.mean(xs), IntegerType())
total = udf(lambda xs: sum(xs), DoubleType())
kept = udf(lambda x: round(x, 2), DoubleType())


# The values decide, not a wrong annotation.
@udf(DoubleType())
def scaled(x) -> int:
    return x * 0.5


# A nested function's return is not the UDF's.
@udf(DoubleType())
def outer(x):
    def inner():
        return 0

    return float(x) + inner()


# Arrow casts the value to the declared type.
arrow = udf(lambda x: 0, DoubleType(), useArrow=True)
maybe = udf(lambda x: 0, DoubleType(), useArrow=USE_ARROW)


@pandas_udf("double")
def vectorised(s):
    return 0


# The name holds what the decorator made of the function.
@as_float
def zero(x):
    return 0


zero_udf = udf(zero, DoubleType())

# Two types: pyspark takes the first.
@udf("string", "int")
def shout(s):
    return s.upper()


# Types with more than one Python type, or read from elsewhere.
day = udf(lambda x: 0, DateType())
items = udf(lambda x: [0], ArrayType(DoubleType()))
from_schema = udf(lambda x: 0, spark.table("t").schema["a"].dataType)
