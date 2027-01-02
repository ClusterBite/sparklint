from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data").filter("id > 0")
ZERO = 0
ONE = 1
TWO = 2
EMPTY = 0.0

# The number compared with may be a name holding 0 / 1, or a float zero.
if df.count() == ZERO:  # expect: ACT006
    pass
if df.count() >= ONE:  # expect: ACT006
    pass
if ONE > df.count():  # expect: ACT006
    pass
if df.count() > 0.0:  # expect: ACT006
    pass
if df.count() != EMPTY:  # expect: ACT006
    pass


def held():
    n = df.count()  # expect: ACT006 ~"only used as an emptiness check"
    if n == ZERO:
        return None
    return "rows"


# Not emptiness checks: other numbers, names that are not one constant.
if df.count() > TWO:
    pass
if df.count() == 0.5:
    pass

limit = 0
if spark.conf.get("x"):
    limit = 1
if df.count() == limit:
    pass


def param(k):
    if df.count() > k:
        pass


# A bool is not read as a number here.
if df.count() == False:
    pass
