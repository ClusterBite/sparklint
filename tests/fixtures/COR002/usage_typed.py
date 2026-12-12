from pyspark.sql import functions as F


# A Column typed only by its use (a parameter frame used as a DataFrame) is a
# Column for the chain check too, the same as for the precedence check (COR003).
def keep_range(frame, low):
    frame = frame.withColumn("one", F.lit(1))
    a = frame.filter(1 < frame.a < 5)  # expect: COR002 ~"Chained comparison on a Column"
    b = frame.filter(frame.lo <= frame.t < frame.hi)  # expect: COR002 ~"Chained comparison"
    c = frame.filter(frame.a < low < 5)  # expect: COR002 ~"Chained comparison"
    # Not reported: only the last comparison has a Column, or no Column at all.
    d = frame.filter(1 < 2 < frame.a)
    e = 1 < low < 5
    return a, b, c, d, e
