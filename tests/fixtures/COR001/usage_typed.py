from pyspark.sql import functions as F


# A Column typed only by its use (a parameter frame used as a DataFrame) counts the
# same as one on an annotated DataFrame.
def missing(frame, low):
    frame = frame.withColumn("one", F.lit(1))
    a = frame.filter(frame.a == None)  # expect: COR001 ~"Column == None"
    b = frame.filter(None != frame.a)  # expect: COR001 ~"Column != None"
    c = frame.filter(frame.a.isin("x", None))  # expect: COR001 ~"None in isin()"
    d = frame.filter(~frame.a.isin("x", None))  # expect: COR001 ~"~isin() with None"
    # Not reported: a Python value, an isin list without None.
    e = low == None
    f = frame.filter(frame.a.isin("x", "y"))
    return a, b, c, d, e, f
