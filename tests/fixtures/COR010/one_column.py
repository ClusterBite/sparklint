from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")
cols = ["id", "name"]
row_id = f"__row_hash_{a.columns[0]}"
id_col = F.col("id")

# Not reported: both sides keep exactly one column, so their columns line up by
# position whatever they are called.
ids = a.groupBy(row_id).count().filter("count > 1").select(row_id)
pairs = a.join(b, "k").select(F.explode(F.array("x", "y")).alias(row_id))
violating = ids.union(pairs).distinct()
left_only = a.select(id_col).subtract(b.select("other_id"))
renamed = a.select("id").intersect(b.select(F.col("key").alias("id")))


def one_level(left: DataFrame, right: DataFrame, scol, other):
    # A parameter may hold a list: reported.
    return left.select(scol).union(right.select(other))  # expect: COR010


# Reported: a star or a list keeps more than one column.
starred = a.select("*").union(b.select("id"))  # expect: COR010
listed = a.select(cols).union(b.select(row_id))  # expect: COR010
spread = a.select(*cols).exceptAll(b.select("id"))  # expect: COR010
