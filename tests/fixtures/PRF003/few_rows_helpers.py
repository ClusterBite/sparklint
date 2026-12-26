from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from platform_env import ExecEnv

spark = SparkSession.builder.getOrCreate()


def bounds(df: DataFrame, name: str) -> DataFrame:
    values = df.select(F.col(name).alias("value"))
    middle = values.agg(F.percentile_approx("value", 0.5).alias("median"))
    stats = values.crossJoin(middle).agg(F.first("median").alias("median"))
    return stats.select((F.col("median") * 2).alias("upper"))


def tag(df: DataFrame, run: str) -> DataFrame:
    # The session is another module's: `createDataFrame` says it is one.
    note = ExecEnv.SESSION.createDataFrame([{"run": {"name": run, "ok": True}}], schema=ExecEnv.SCHEMA)
    return df.crossJoin(note.withColumnRenamed("run", "tmp_run"))


def flag(df: DataFrame) -> DataFrame:
    return df.crossJoin(bounds(df, "x"))


def regions(names: list) -> DataFrame:
    return ExecEnv.SESSION.createDataFrame([("eu",), ("us",)], ["region"])


def pairs(df: DataFrame, ids) -> DataFrame:
    a = df.crossJoin(regions([]))  # expect: PRF003[info]
    b = df.crossJoin(ExecEnv.SESSION.createDataFrame(ids, "id long"))  # expect: PRF003[warning]
    return a.join(b, "id")
