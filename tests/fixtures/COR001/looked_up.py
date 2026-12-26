from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()


# `in` says the name holds a dict.
def held(df, key):
    if key in df and df[key] is not None:
        return df[key]
    return None


def column(df: DataFrame, key):
    if df[key] is not None:  # expect: COR001
        return df
    return None
