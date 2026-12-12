from functools import reduce

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
a = spark.table("a")
b = spark.table("b")
cols = ["x", "y"]
names = ["a", "b"]
dims = [spark.table(t) for t in ["d1", "d2"]]


class Splitter:
    def __init__(self):
        self.df = spark.table("t")

    def folds(self, n):
        parts = [self.df.where(F.col("k") == i) for i in range(n)]
        return reduce(DataFrame.union, parts)


# Not reported: every item of the fold has the same columns by construction.
# Rows-only steps may read the comprehension variable; other steps may not.
splits = [df.filter(F.col("part") == i).drop("part") for i in range(1, 5)]
folds = [
    (reduce(lambda x, y: x.union(y), splits[: i + 1]), splits[i + 1])
    for i in range(3)
]
by_fn = reduce(DataFrame.union, splits)
by_fn_all = reduce(DataFrame.unionAll, [df.where(F.col("d") == d) for d in ["mon", "tue"]])
gen = reduce(lambda x, y: x.union(y), (df.limit(n) for n in [1, 2]))
same_list = reduce(DataFrame.union, [a.select(cols), b.select(cols)])
literal_pair = reduce(lambda acc, f: acc.union(f), [a.filter("x > 1"), a.filter("x < 0")])
held = splits
via_name = reduce(DataFrame.union, held)
selected = reduce(DataFrame.union, [df.select(cols).where(F.col("k") == i) for i in range(3)])
if names:
    per_path = [a.filter("x > 1"), a.limit(5)]
else:
    per_path = [b.filter("x > 1"), b.limit(5)]
paths_each_same = reduce(DataFrame.union, per_path)
# Steps that keep the receiver's columns whatever the other frame is.
semi = reduce(DataFrame.union, [df.join(d, "id", "left_semi") for d in dims])
anti = reduce(DataFrame.union, [df.join(d, on="id", how="left_anti") for d in dims])
by_name = reduce(DataFrame.union, [df.unionByName(d) for d in dims])
# Column values may read the variable; the names the steps add, drop or rename may not.
fold_value = reduce(DataFrame.union, [df.withColumn("fold", F.lit(i)) for i in range(3)])
renamed = reduce(
    DataFrame.union,
    [df.filter(F.col("k") == i).withColumnRenamed("k", "key").drop("t") for i in range(3)],
)
literal_derived = reduce(DataFrame.union, [df.withColumn("fold", F.lit(0)), df.withColumn("fold", F.lit(1))])
# A step with no column answer whose arguments read nothing the comprehension binds.
per_day = reduce(DataFrame.union, [df.filter(F.col("d") == i).groupBy("k").agg(F.sum("v")) for i in range(3)])
joined = reduce(DataFrame.union, [df.filter(F.col("d") == i).join(a, "id") for i in range(3)])
picked = reduce(DataFrame.union, [df.filter(F.col("d") == i)[["k", "v"]] for i in range(3)])

# Reported: the items may differ.
tables = reduce(DataFrame.union, [spark.table(t) for t in names])  # expect: COR010
per_col = reduce(lambda x, y: x.union(y), [df.select(c) for c in cols])  # expect: COR010
loop_var = reduce(DataFrame.union, [f.filter("x > 1") for f in [a, b]])  # expect: COR010
column_step = reduce(DataFrame.union, [df.withColumn(c, F.lit(1)) for c in cols])  # expect: COR010
mixed = reduce(DataFrame.union, [a, b])  # expect: COR010
with_init = reduce(lambda acc, f: acc.union(f), splits, a)  # expect: COR010
reshaped = reduce(lambda x, y: x.union(y.drop("k")), splits)  # expect: COR010
grown = [df.filter(F.col("p") == i) for i in range(3)]
grown.append(a)
filled = reduce(DataFrame.union, grown)  # expect: COR010
if names:
    one_side = [a.filter("x > 1"), a.limit(5)]
else:
    one_side = [a.filter("x > 1"), b.limit(5)]
branches = reduce(DataFrame.union, one_side)  # expect: COR010
inner = reduce(DataFrame.union, [df.join(d, "id") for d in dims])  # expect: COR010
missing = reduce(DataFrame.union, [df.unionByName(d, allowMissingColumns=True) for d in dims])  # expect: COR010
how_var = reduce(DataFrame.union, [df.join(dims[0], "id", h) for h in ["left_semi", "inner"]])  # expect: COR010
name_literal = reduce(DataFrame.union, [df.withColumn(c, F.lit(1)) for c in ["p", "q"]])  # expect: COR010
dropped_var = reduce(DataFrame.union, [df.drop(c) for c in cols])  # expect: COR010
agg_var = reduce(DataFrame.union, [df.groupBy("k").agg(F.sum(c)) for c in cols])  # expect: COR010
literal_names = reduce(DataFrame.union, [df.withColumn("p", F.lit(0)), df.withColumn("q", F.lit(0))])  # expect: COR010
