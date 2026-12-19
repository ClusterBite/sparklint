import operator
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

a = spark.table("a")
b = spark.table("b")

# A held list / reduce of conditions that are all true constrains nothing.
always = [F.lit(True)]
r1 = a.join(b, always)  # expect: PRF003
r2 = a.join(b, reduce(operator.and_, [F.lit(True), F.lit(True)]))  # expect: PRF003
r3 = a.join(b, reduce(operator.or_, [a.id == b.id, F.lit(True)]))  # expect: PRF003

# Traps: a real key in the list / fold, an AND with a real key.
keyed = [F.lit(True)]
keyed.append(a.id == b.id)
r4 = a.join(b, keyed)
r5 = a.join(b, reduce(operator.and_, [a.id == b.id, F.lit(True)]))
