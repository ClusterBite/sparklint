from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def totals(df: DataFrame) -> DataFrame:
    return df.agg(F.sum("x"), F.max("y"))


def table(name: str) -> DataFrame:
    return spark.table(name)


def history(spark: SparkSession, path: str, limit: int = 20) -> DataFrame:
    Table = lazy_class()
    return Table.forPath(spark, path).history(limit)


a = totals(spark.table("t")).collect()
b = history(spark, "/gold", limit=1).select("version").collect()
c = table("t").collect()  # expect: ACT002[warning]
