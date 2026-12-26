from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf
from pyspark.sql.types import StringType


def low(s):
    return s.lower()


def up(s):
    return s.upper()


# The factory called with its function in a second step.
a = F.udf(returnType="string")(low)  # expect: UDF001 ~"F.lower()"
b = udf("string")(lambda s: s.lower())  # expect: UDF001
c = udf(StringType())(f=low)  # expect: UDF001
d = udf(None, "string")(low)  # expect: UDF001

# The function through further names.
alias = low
second = alias
e = F.udf(alias, "string")  # expect: UDF001
f = F.udf(second, "string")  # expect: UDF001

# The factory held in a name, called or used as a decorator.
string_udf = F.udf(returnType="string")
g = string_udf(low)  # expect: UDF001


@string_udf  # expect: UDF001
def dec(s):
    return s.lower()


# Every path of the function and of the factory must be known.
if spark.conf.get("mode") == "a":
    same = low
    differs = low
    unknown = low
    mk = udf("string")
    maybe = udf("string")
else:
    same = low
    differs = up
    unknown = make()
    mk = udf(StringType())
    maybe = make()

h = F.udf(same, "string")  # expect: UDF001
i = F.udf(differs, "string")
j = F.udf(unknown, "string")
k = mk(low)  # expect: UDF001
m = maybe(low)

# A factory alone, a pandas factory, a factory that is a parameter.
n = udf("string")
o = pandas_udf("string")(low)


def build(factory, fn):
    return factory(low), udf("string")(fn), udf(fn)


# Calling the UDFs makes no second finding.
df.select(a(F.col("x")), b(F.col("x")), g(F.col("x")), dec(F.col("x")))
