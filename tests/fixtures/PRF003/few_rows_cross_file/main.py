from pyspark.sql import DataFrame

from stats import bounds, ids


def flag(df: DataFrame) -> DataFrame:
    return df.crossJoin(bounds(df))


def pairs(df: DataFrame) -> DataFrame:
    return df.crossJoin(ids(df))  # expect: PRF003[warning]
