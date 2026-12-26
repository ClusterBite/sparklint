from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def bounds(df: DataFrame) -> DataFrame:
    return df.agg(F.min("x").alias("lo"), F.max("x").alias("hi"))


def ids(df: DataFrame) -> DataFrame:
    return df.select("id")
