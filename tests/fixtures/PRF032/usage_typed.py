from pyspark.sql import functions as F


# Frames typed only by their use (parameters used as DataFrames) read the join
# condition the same as annotated ones.
def joins(left, right):
    left = left.withColumn("one", F.lit(1))
    right = right.withColumn("one", F.lit(1))
    a = left.join(right, (left.id == right.id) | (left.k == right.k), "inner")  # expect: PRF032
    # Not reported: the same key in every branch.
    b = left.join(right, ((left.id == right.id) & (left.a > 1)) | ((left.id == right.id) & (left.b > 1)), "inner")
    return a, b
