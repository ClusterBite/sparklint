# What the turns of a loop differ in decides the advice: columns go into one select, and
# steps that build on each other cannot be merged (info).
import numpy as np
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
sc = spark.sparkContext
df = spark.table("cat.db.events")


def null_counts(names):
    for c in names:
        print(c, df.filter(F.col(c).isNull()).count())  # expect: ACT005[warning] ~"one job per column" help~"unpivot"
    return {c: df.select(c).distinct().count() for c in df.columns}  # expect: ACT005[warning] ~"one job per column"


def few_columns():
    for c in ["a", "b"]:
        df.agg(F.max(c)).collect()  # expect: ACT005[info] ~"one job per column"


def one_file_per_column(names):
    # A write per column is a file per column: one select would not do.
    for c in names:
        df.select(c).write.parquet(f"/out/{c}")  # expect: ACT005[warning] ~"one job per iteration"


def values_of_a_column(days):
    for d in days:
        df.filter(F.col("day") == d).count()  # expect: ACT005[warning] ~"one job per iteration" help~"groupBy the loop key"


def kmeans(points: DataFrame, centers):
    moved = 1.0
    while moved > 0.01:
        near = points.rdd.map(lambda p: (closest(p, centers), (p, 1)))
        new = near.reduceByKey(add).collect()  # expect: ACT005[info] ~"needs the result of the one before" help~"Cache"
        moved = sum(np.sum((centers[i] - p) ** 2) for i, p in new)
        for i, p in new:
            centers[i] = p


def gradient_descent(points: DataFrame, w):
    for _ in range(500):
        w -= points.rdd.map(lambda p: gradient(p, w)).reduce(add)  # expect: ACT005[info] ~"needs the result"


def page_rank(links, ranks: DataFrame):
    for i in range(100):
        ranks = links.join(ranks, "page").groupBy("target").agg(F.sum("rank").alias("rank"))
        ranks.write.mode("overwrite").parquet("/tmp/ranks")  # expect: ACT005[info] ~"needs the result"


def read_by_a_helper(names):
    # The method of a module or an object reads another table each time ..
    for t in names:
        orders_df = tools.load(spark, t)
        orders_df.toPandas()  # expect: ACT005[info]
    # .. but not one that is handed the same frame.
    for k in names:
        top_df = tools.top(df, k)
        top_df.toPandas()  # expect: ACT005[warning]


def files(paths):
    for p in paths:
        sc.textFile(p).collect()  # expect: ACT005[info]
