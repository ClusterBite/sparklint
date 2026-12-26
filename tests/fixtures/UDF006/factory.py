from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf
from pyspark.sql.types import *


def double(x):
    return x * 2


# No return type in either step.
a = udf()(double)  # expect: UDF006
b = udf(useArrow=True)(lambda x: x * 2)  # expect: UDF006
untyped = F.udf(useArrow=True)
c = untyped(double)  # expect: UDF006
alias = double
d = F.udf(alias)  # expect: UDF006


@untyped  # expect: UDF006
def dec(x):
    return x * 2


@udf(None)  # expect: UDF006
def none_given(x):
    return x * 2


# A function whose name looks like a type or a constant is still a function.
def to_intType(x):
    return x * 2


DOUBLE = lambda x: x * 2
e = udf(to_intType)  # expect: UDF006
f = udf(DOUBLE)  # expect: UDF006

# The factory call gives the return type.
g = udf("int")(double)
h = udf(IntegerType())(double)
i = udf(returnType="int")(double)
j = udf(None, "int")(double)
int_udf = udf("int")
k = int_udf(double)
SCHEMA = StructType().add("a", "int")
m = udf(SCHEMA)(double)
opts = {"returnType": "int"}
n = udf(**opts)(double)


@int_udf
def typed(x):
    return x * 2


@udf(SCHEMA)
def typed_schema(x):
    return x * 2


@udf(imported_type)
def typed_unknown(x):
    return x * 2


# One path without a type: not reported.
if flag:
    maybe = udf()
else:
    maybe = udf("int")
o = maybe(double)

p = pandas_udf("int")(double)
