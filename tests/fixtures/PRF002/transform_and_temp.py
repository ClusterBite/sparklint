# Column steps reached through a DataFrame.transform callback (lambda or same-file
# def) or one temp name in the loop body. No fix for these shapes.
from pyspark.sql import DataFrame


def lower(d: DataFrame, c: str) -> DataFrame:
    """Lower-case one column name."""
    return d.withColumnRenamed(c, c.lower())


def lambda_rename(df: DataFrame, cols):
    for c in cols:
        df = df.transform(lambda d, c=c: d.withColumnRenamed(c, c.lower()))  # expect: PRF002 ~".withColumnRenamed() in a loop"
    return df


def def_rename(df: DataFrame, cols):
    for c in cols:
        df = df.transform(lower, c)  # expect: PRF002 ~".withColumnRenamed() in a loop"
    return df


def temp_drop(df: DataFrame, cols):
    for c in cols:
        out = df.drop(c)  # expect: PRF002 ~".drop() in a loop"
        df = out
    return df


# A transform that keeps the columns is no column step.
def keeps(df: DataFrame, cols):
    for c in cols:
        df = df.transform(lambda d: d.alias(c))
    return df
