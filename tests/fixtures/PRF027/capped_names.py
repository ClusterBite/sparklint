from typing import Any

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
fast = len("a") > 3

# However the sort gets its name, a cap on every use still reaches it.
a: DataFrame = df.orderBy(F.rand())
a.limit(10).write.parquet("a")
b: DataFrame = spark.sql("SELECT * FROM events ORDER BY rand()")
b.select("id").show(5)
b2: Any = df.orderBy(F.rand())
b2.limit(3).show()
if (c := df.orderBy(F.rand())) is not None:
    c.limit(10).write.parquet("c")
if d := df.orderBy(F.rand()):
    d.limit(10).write.parquet("d")
(e := df.orderBy(F.rand())).limit(3).show()
(f := df.orderBy(F.rand())).printSchema()
f.limit(3).show()
g = df.orderBy(F.rand()) if fast else df
g.limit(10).write.parquet("g")
h = df if fast else df.orderBy(F.rand())
h2: DataFrame = h.select("id")
h2.take(3)
(df.orderBy(F.rand()) if fast else df).limit(3).show()
i = df.orderBy(F.rand())
i2 = i if fast else df
i2.limit(3).show()

# One use sorts every row.
j: DataFrame = df.orderBy(F.rand())  # expect: PRF027
j.write.parquet("j")
j.limit(3).show()
k = df.orderBy(F.rand()) if fast else df  # expect: PRF027
k.write.parquet("k")
k.limit(3).show()
if (m := df.orderBy(F.rand())) is not None:  # expect: PRF027
    m.limit(3).show()
    m.toPandas()

# The walrus hands its value on as well: the name's uses are not all of them.
(n := df.orderBy(F.rand())).write.parquet("n")  # expect: PRF027
n.limit(3).show()
helper(o := df.orderBy(F.rand()))  # expect: PRF027
o.limit(3).show()
p = (q := df.orderBy(F.rand()))  # expect: PRF027
q.limit(3).show()

# A cap on a join or union is no cap on its sides, whichever side the sort is.
r = df.orderBy(F.rand())  # expect: PRF027
df.join(r, "id").limit(3).show()
s: DataFrame = df.orderBy(F.rand())  # expect: PRF027
s.union(df).limit(3).show()
t = df.orderBy(F.rand())  # expect: PRF027
F.broadcast(t).limit(3).show()

# A name annotated as something else is not followed.
u: pd.DataFrame = df.orderBy(F.rand())  # expect: PRF027
u.limit(3).show()

# Read at the start of the next round, before the sort.
v = df
for day in range(3):
    v.limit(3).show()
    v = df.where(F.col("day") == day).orderBy(F.rand())  # expect: PRF027
    v.limit(3).show()


# Used in a function written before the sort, or handed out of one.
def early():
    w.limit(3).show()


w = df.orderBy(F.rand())  # expect: PRF027


def out(frame: DataFrame) -> DataFrame:
    x: DataFrame = frame.orderBy(F.rand())  # expect: PRF027
    x.limit(3).show()
    return x
