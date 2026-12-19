from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import lit

spark = SparkSession.builder.getOrCreate()

a = spark.table("a")
b = spark.table("b")

# a condition held in a name that is None / True on every path
cond = None
r1 = a.join(b, cond)  # expect: PRF003
always = F.lit(True)
r2 = a.join(b, on=always, how="inner")  # expect: PRF003
ALL = True
r3 = a.join(b, lit(ALL))  # expect: PRF003

# traps: a name that is a real condition on one path, a False literal, a column name
key = None
if spark:
    key = "id"
r4 = a.join(b, key)
r5 = a.join(b, F.lit(False))
name = "id"
r6 = a.join(b, name)
