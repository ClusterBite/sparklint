from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

a = spark.table("a")
b = spark.table("b")

# a condition Spark folds to `true`: SQL text, a comparison of two literals
r1 = a.join(b, F.expr("true"))  # expect: PRF003
r2 = a.join(b, F.expr("1 = 1"))  # expect: PRF003
r3 = a.join(b, F.lit(1) == F.lit(1))  # expect: PRF003
r4 = a.join(b, on=F.expr("1 = 1 AND TRUE"), how="inner")  # expect: PRF003

# traps: false / unread literal conditions, a key next to a literal
r5 = a.join(b, F.expr("false"))
r6 = a.join(b, F.lit(1) == F.lit(2))
r7 = a.join(b, (a.id == b.id) & F.expr("1 = 1"))
r8 = a.join(b, F.expr("a.id = b.id"))
