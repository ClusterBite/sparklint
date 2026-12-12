from pyspark.sql import functions as F


# Frames typed only by their use (parameters used as DataFrames) read the join
# condition the same as annotated ones.
def joins(left, right):
    left = left.withColumn("one", F.lit(1))
    right = right.withColumn("one", F.lit(1))
    a = left.join(right, left.ts < right.ts, "inner")  # expect: PRF004
    b = left.join(right, left.ts.between(right.lo, right.hi), "inner")  # expect: PRF004
    # Not reported: an equality key.
    c = left.join(right, left.id == right.id, "inner")
    return a, b, c
