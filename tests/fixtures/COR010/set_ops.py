from functools import reduce

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
a = spark.table("a").select("id", "name")
b = spark.table("b").select("name", "id")
frames = [spark.table(t) for t in ["a", "b"]]
cols = ["id", "name"]

# Set operations compare the rows column by column, by position, like union.
common = a.intersect(b)  # expect: COR010 ~".intersect() matches columns by position" !~"union" help~"a.select(*cols).intersect("
common_all = a.intersectAll(b)  # expect: COR010 ~".intersectAll()" !~"union"
removed = a.subtract(b)  # expect: COR010 ~".subtract()" !~"union"
removed_all = a.exceptAll(b)  # expect: COR010 ~".exceptAll()" !~"union" help~"exceptAll("
removed_kw = a.exceptAll(other=b)  # expect: COR010 ~".exceptAll()"
unbound = DataFrame.intersect(a, b)  # expect: COR010 ~".intersect()"
folded = reduce(DataFrame.intersect, [a, b])  # expect: COR010 ~"reduce(DataFrame.intersect, …)" !~"union" help~"reduce(DataFrame.intersect, [f.select"
folded_sub = reduce(DataFrame.subtract, frames)  # expect: COR010 ~"reduce(DataFrame.subtract, …)"
lam = reduce(lambda x, y: x.exceptAll(y), frames)  # expect: COR010 ~".exceptAll()"
unioned = a.union(b)  # expect: COR010 ~".union()"
chained = unioned.exceptAll(b)  # expect: COR010 ~".exceptAll()"

# Not reported: the same column list on both sides, the same frame after rows-only
# steps, the other side re-selected with the receiver's columns.
same_list = a.select(cols).intersect(b.select(cols))
same_star = a.select(*cols).subtract(b.select(*cols))
same_frame = a.filter(F.col("id") > 1).exceptAll(a.filter(F.col("id") > 5))
aligned = a.intersectAll(b.select(a.columns))
by_name = a.unionByName(b).exceptAll(a.unionByName(b))


# Not reported: both sides select the same references (names, attribute chains).
k1, k2 = "id", "name"
same_names = a.select(k1, k2).subtract(b.select(k1, k2))


class Evaluation:
    def __init__(self, col_user, col_item):
        self.train = spark.table("train")
        self.reco = spark.table("reco")
        self.col_user = col_user
        self.col_item = col_item

    def overlap(self):
        return self.train.select(self.col_user, self.col_item).intersect(
            self.reco.select(self.col_user, self.col_item)
        )

    def flipped(self):
        return self.train.select(self.col_user, self.col_item).intersect(  # expect: COR010
            self.reco.select(self.col_item, self.col_user)
        )


# Not reported: untyped frames that keep the receiver's columns on both sides
# (exceptAll / intersectAll / unionAll are DataFrame-only method names).
def symmetric_difference(left, right):
    sdf_self = left.spark_frame.select(left.index_columns)
    sdf_other = right.spark_frame.select(right.index_columns)
    return sdf_self.unionAll(sdf_other).exceptAll(sdf_self.intersectAll(sdf_other))


# A column with another name is no sign of another order; one at another place is.
same_places = a.select(k1, "x").subtract(b.select(k2, "x"))
other_refs = a.select(k1, "x").subtract(b.select("x", k2))  # expect: COR010

# Not reported: a fold over slices of one frame (every item has the same columns).
events = spark.table("events")
slices = [events.filter(F.col("part") == i) for i in range(4)]
overlap = reduce(DataFrame.intersect, slices)
leftover = reduce(lambda x, y: x.subtract(y), slices)

# Not reported: not DataFrames.
rdd = spark.sparkContext.parallelize([1, 2])
rdd_left = rdd.subtract(spark.sparkContext.parallelize([2]))
rdd_common = rdd.intersection(rdd)
py_common = {1, 2}.intersection({2})
