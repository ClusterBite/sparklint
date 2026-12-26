from abc import ABC

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
big = spark.table("events")


# A few rows more in each round: a plan of so many unions stays small.
def newest(tables: list) -> DataFrame:
    out = None
    for t in tables:
        part = spark.table(t).orderBy(F.desc("ts")).limit(1)
        out = part if out is None else out.union(part)
    return out


for row in newest(TABLES).collect():
    print(row)


# Twice as many, ten times as many in each round.
def doubled(n: int) -> DataFrame:
    df = spark.range(10)
    while n:
        df = df.union(df)
        n -= 1
    return df


for row in doubled(30).collect():  # expect: ACT004[warning]
    print(row)

small = spark.createDataFrame([(1,), (2,)], "id long")
for i in range(8):
    small = small.union(small)
for row in small.collect():
    print(row)

grid = spark.range(10)
for name in NAMES:
    grid = grid.crossJoin(spark.range(10).withColumnRenamed("id", name))
for row in grid.collect():  # expect: ACT004[warning]
    print(row)


# A frame of another table in each round.
def grown(tables: list) -> DataFrame:
    df = big.limit(1)
    for t in tables:
        df = df.union(spark.table(t))
    return df


for row in grown(TABLES).collect():  # expect: ACT004[warning]
    print(row)


# Which class answers is not known here.
class Source:
    def rows(self) -> DataFrame:
        return spark.createDataFrame([], "id long")

    def own(self) -> DataFrame:
        return spark.createDataFrame([], "id long")

    def go(self):
        for row in self.rows().collect():  # expect: ACT004[warning]
            print(row)
        for row in self.own().collect():
            print(row)


class Middle(Source):
    pass


class Events(Middle):
    def rows(self) -> DataFrame:
        return big


class Step(ABC):
    def rows(self) -> DataFrame:
        return spark.createDataFrame([], "id long")

    def go(self):
        for row in self.rows().collect():  # expect: ACT004[warning]
            print(row)


# No limit given: every version.
def versions(path: str, limit: int = None) -> DataFrame:
    return DeltaTable.forPath(spark, path).history(limit)


def last_versions(path: str, limit: int = None) -> DataFrame:
    if limit is None:
        limit = 10
    return DeltaTable.forPath(spark, path).history(limit)


for row in versions("/gold").collect():  # expect: ACT004[warning]
    print(row)

# Not one row per group any more.
for row in big.groupBy("k").agg(F.collect_list("x").alias("xs")).select(F.explode("xs")).collect():  # expect: ACT004[warning]
    print(row)
# An array written here.
for row in big.agg(F.min("x").alias("a"), F.max("x").alias("b")).select(F.explode(F.array("a", "b"))).collect():
    print(row)
# A calendar of one row.
for row in spark.range(1).select(F.explode(F.sequence(F.to_date(F.lit("2020-01-01")), F.current_date()))).collect():
    print(row)


# The files of a folder on one path, no rows on the other.
def read_all(paths: list) -> DataFrame:
    parts = []
    for p in paths:
        parts.append(spark.read.csv(p))
    if parts:
        out = reduce(lambda a, b: a.union(b), parts)
    else:
        out = spark.createDataFrame([], "id long")
    return out


for row in read_all(PATHS).collect():  # expect: ACT004[warning]
    print(row)


# Any frame on the path without a limit.
def shown(df, rows: int = None):
    if hasattr(df, "collect"):
        if rows is not None:
            df = df.limit(rows)
        for row in df.collect():  # expect: ACT004[warning]
            print(row)


# A fitted model gives back the rows it is given.
def scored(stages: list):
    frame = spark.createDataFrame([(1, 2)], ["a", "b"])
    for stage in stages:
        frame = stage.fit(frame).transform(frame)
    for row in frame.collect():
        print(row)
    for stage in stages:
        frame = stage.anything(frame)
    for row in frame.collect():  # expect: ACT004[warning]
        print(row)
