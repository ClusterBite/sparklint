from functools import reduce

from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()
frames = [spark.table(t) for t in ["a", "b"]]
a = spark.table("a")
b = spark.table("b")

# Every spelling of a combine by position is read the same way.
lam = reduce(lambda x, y: x.union(y), frames)  # expect: COR010
lam_init = reduce(lambda acc, f: acc.unionAll(f), frames, a)  # expect: COR010
unbound = DataFrame.union(a, b)  # expect: COR010
unbound_kw = DataFrame.unionAll(a, other=b)  # expect: COR010
u = DataFrame.union
held = u(a, b)  # expect: COR010

# Not reported: by name, the same frame on both sides, not frames.
by_name = reduce(lambda x, y: x.unionByName(y), frames)
unbound_by_name = DataFrame.unionByName(a, b)
same = DataFrame.union(a, a.filter("x > 1"))
sets = reduce(lambda x, y: x.union(y), [{1}, {2}])
