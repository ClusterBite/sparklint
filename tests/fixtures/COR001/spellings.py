from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data")

# One NULL answer for Python and SQL: typed NULLs and names holding F.lit(None).
NULL = F.lit(None)
TYPED = F.lit(None).cast("int")
a = df.filter(F.col("x") == NULL)  # expect: COR001 ~"Column == None"
b = df.filter(F.col("x") != TYPED.alias("t"))  # expect: COR001 ~"Column != None"
c = spark.sql("SELECT * FROM t WHERE x = CAST(NULL AS INT)")  # expect: COR001 ~"`= NULL`"
d = df.filter("x <> NULL::string")  # expect: COR001 ~"`<> NULL`"
e = df.filter("CAST(NULL AS DECIMAL(10, 2)) = x")  # expect: COR001 ~"`= NULL`"

# The items of an isin() test: a list held in a name, a spread, later appends.
VALS = ["a", None]
GROWN = ["a"]
GROWN.append(NULL)
f = df.filter(F.col("x").isin(VALS))  # expect: COR001 ~"None in isin()"
g = df.filter(F.col("x").isin(*["a", None]))  # expect: COR001 ~"None in isin()"
h = df.filter(F.col("x").isin(GROWN))  # expect: COR001 ~"None in isin()"
i = spark.sql("SELECT * FROM t WHERE x IN (1, CAST(NULL AS INT))")  # expect: COR001 ~"`IN (.., NULL)`"

# Polarity from the condition: a test held in a name and negated where it is read,
# SQL NOT around the test.
cond = F.col("x").isin("a", None)  # expect: COR001 ~"~isin() with None"
j = df.filter(~cond)
k = df.filter("NOT (x IN (1, NULL))")  # expect: COR001 ~"`NOT IN (.., NULL)`"
both = F.col("x").isin("a", None)  # expect: COR001 ~"None in isin()"
m = df.filter(~both).union(df.filter(both))

# Not reported.
n1 = df.filter("NOT (y = 1 AND x IN (1, 2))")
n2 = df.filter(F.col("x").isin(*["a", "b"]))
n3 = df.filter("x = CAST(y AS INT)")
n4 = df.filter(F.col("x") == F.lit(None) + 1)
