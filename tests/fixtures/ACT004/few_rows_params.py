from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
big = spark.table("events")
few = big.limit(5)


# As many rows as the frame it is given.
def tidy(df: DataFrame) -> DataFrame:
    return df.withColumn("a", F.trim("a"))


for row in tidy(few).collect():
    print(row)
for row in tidy(df=few).collect():
    print(row)
for row in few.transform(tidy).collect():
    print(row)
for row in tidy(tidy(few)).collect():
    print(row)
for row in tidy(big).collect():  # expect: ACT004[warning]
    print(row)
for row in big.transform(tidy).collect():  # expect: ACT004[warning]
    print(row)
for row in tidy(tidy(big)).collect():  # expect: ACT004[warning]
    print(row)


# One more row for the summary it is given, or the first one.
def add_measure(name: str, *, data: DataFrame, rows: int = 1, summary: DataFrame | None = None) -> DataFrame:
    line = data.selectExpr(f"'{name}' AS measure").limit(rows)
    if summary is not None:
        return summary.union(line)
    return line


def summarize(data: DataFrame) -> DataFrame:
    out = add_measure("schema", data=data)
    out = add_measure("count", data=data, summary=out)
    for name in ("min", "max"):
        out = add_measure(name, data=data, summary=out)
    return out


for row in summarize(big).collect():
    print(row)
for row in add_measure("count", data=big, summary=big).collect():  # expect: ACT004[warning]
    print(row)
# What is spread is not read.
for row in add_measure("count", data=big, **OPTIONS).collect():  # expect: ACT004[warning]
    print(row)


# Both have to be few.
def both(a: DataFrame, b: DataFrame) -> DataFrame:
    return a.unionByName(b)


for row in both(few, few).collect():
    print(row)
for row in both(few, big).collect():  # expect: ACT004[warning]
    print(row)
for row in both(big, few).collect():  # expect: ACT004[warning]
    print(row)


# Another frame on one path.
def or_all(df: DataFrame, every: bool) -> DataFrame:
    if every:
        return big
    return df


for row in or_all(few, True).collect():  # expect: ACT004[warning]
    print(row)


# The parameter is given another value.
def rebound(df: DataFrame) -> DataFrame:
    df = big.select("id")
    return df


for row in rebound(few).collect():  # expect: ACT004[warning]
    print(row)


# The outer function's parameter says nothing of the inner one's.
def outer(df: DataFrame) -> DataFrame:
    def inner(other: DataFrame) -> DataFrame:
        return df

    for row in inner(few).collect():  # expect: ACT004[warning]
        print(row)
    return df


# Every array of the few rows is as long as the data made it; one row that holds a whole
# column gives it all back.
def ids(df: DataFrame) -> DataFrame:
    return df.agg(F.collect_set("id").alias("ids")).select(F.explode("ids").alias("id"))


for row in ids(big).collect():  # expect: ACT004[warning]
    print(row)


def many(df: DataFrame) -> DataFrame:
    return df.withColumn("n", F.explode(F.sequence(F.lit(1), F.lit(100000000))))


for row in many(few).collect():  # expect: ACT004[warning]
    print(row)


class Reader:
    # Bound: the first argument is the second parameter.
    def pick(self, df: DataFrame) -> DataFrame:
        return df.select("id")

    @staticmethod
    def pick_static(df: DataFrame) -> DataFrame:
        return df.select("id")

    def go(self):
        for row in self.pick(few).collect():
            print(row)
        for row in self.pick_static(few).collect():
            print(row)
        for row in self.pick(big).collect():  # expect: ACT004[warning]
            print(row)
        for row in self.pick_static(big).collect():  # expect: ACT004[warning]
            print(row)
