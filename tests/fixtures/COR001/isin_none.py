from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data")
MISSING = None
MAYBE = None
if spark:
    MAYBE = "x"

# None in an IN list never matches a NULL value.
a = df.filter(F.col("status").isin("open", None))  # expect: COR001[error] ~"None in isin()" help~"isNull()"
b = df.filter(col("status").isin(["open", None]))  # expect: COR001 ~"never matches a NULL value"
c = df.filter(df.status.isin((None,)))  # expect: COR001 ~"None in isin()"
d = df.filter(F.col("status").isin({"open", F.lit(None)}))  # expect: COR001 ~"None in isin()"
e = df.filter(F.col("status").isin("open", MISSING))  # expect: COR001 ~"None in isin()"

# Under ~ the test is never true.
f = df.filter(~F.col("status").isin("open", None))  # expect: COR001[error] ~"~isin() with None" help~"isNotNull()"
g = df.filter(~col("status").isin([None]))  # expect: COR001 ~"never true"

# A name bound only to None is None.
h = df.filter(F.col("status") == MISSING)  # expect: COR001 ~"Column == None"

# SQL text: NULL in a literal IN list.
i = df.filter("status IN ('open', NULL)")  # expect: COR001[error] ~"`IN (.., NULL)`" help~"OR x IS NULL"
j = spark.sql("SELECT * FROM t WHERE status NOT IN ('open', NULL)")  # expect: COR001 ~"`NOT IN (.., NULL)`" ~"never true"
k = df.selectExpr("status in (null) AS flag")  # expect: COR001 ~"`IN (.., NULL)`"

# Not reported.
vals = ["open", None]
n1 = df.filter(F.col("status").isin(["open"]))
n2 = df.filter(F.col("status").isin("open", "None"))
n3 = df.filter(F.col("status").isin("open") | F.col("status").isNull())
n4 = df.filter(F.col("status") == MAYBE)  # bound to None on one path only
n5 = spark.sql("SELECT * FROM t WHERE status IN (SELECT s FROM u)")
n6 = spark.sql("SELECT * FROM t WHERE status IN ('NULL', NULLIF(x, 0))")
n7 = df.filter("status NOT IN ('open') AND status IS NOT NULL")


def only_param(x=None):
    return df.filter(F.col("status") == x)
