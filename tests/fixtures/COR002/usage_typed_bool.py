from pyspark.sql import functions as F


# `and` / `or` / `not` count Columns typed only by their use (a parameter frame used
# as a DataFrame), the same as the chained-comparison check: the shape raises for
# any Column.
def keep_rows(frame, low):
    frame = frame.withColumn("one", F.lit(1))
    a = frame.filter((frame.a > 1) and (frame.b < 3))  # expect: COR002 ~"'and' on Columns"
    b = frame.filter((frame.a > 1) or (frame.b < 3))  # expect: COR002 ~"'or' on Columns"
    c = frame.filter(not (frame.a > 1))  # expect: COR002 ~"'not' on a Column"
    d = frame.filter((frame.a > 1) and low)  # expect: COR002 ~"'and' on Columns"
    if low and frame.a > 1:  # expect: COR002 ~"This test gets a Column from 'and'"
        pass
    # Not reported: the Column is the last operand of a chain whose value is used.
    e = low and frame.a > 1
    return a, b, c, d, e


# A name that only looks like a DataFrame: its pandas attributes are not Columns.
def report(data_df):
    if not data_df.empty and data_df.shape[0] > 1:
        pass
