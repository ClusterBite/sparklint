from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.table("t")
# Partly parenthesised: `a > ((1 & (b < 2)) | (c == 3))`; the fix wraps only `a > 1`.
a = df.filter(F.col("a") > 1 & (F.col("b") < 2) | (F.col("c") == 3))  # expect: COR003
b = df.filter(F.col("a") > 1 & (F.col("b") < 2) & (F.col("c") == 3))  # expect: COR003
# The last leaf of the tree joins the comparison after it.
c = df.filter((F.col("a") > 1) & (F.col("b") < 2) | F.col("c") == 3)  # expect: COR003
# A chain: first leaf to the comparison before, last leaf to the one after.
d = df.filter(F.col("a") > 1 & F.col("x") & 2 < F.col("b"))  # expect: COR003
# `in` raises either way (a Column in a list test): reported, no fix.
e = df.filter(F.col("a") in [1] & F.col("b"))  # expect: COR003
# Not reported: every comparison already parenthesised.
f = df.filter((F.col("a") > 1) & ((F.col("b") < 2) | (F.col("c") == 3)))
