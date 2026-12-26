from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Few rows on one path only.
def sample_or_all(name: str, sample: bool) -> DataFrame:
    if sample:
        return spark.table(name).limit(5)
    return spark.table(name)


for row in sample_or_all("orders", False).collect():  # expect: ACT004[warning]
    print(row)


# What another path returns is not known.
def cached_or_new(cache, name: str) -> DataFrame:
    if name in cache:
        return cache[name]
    return spark.table(name).limit(5)


for row in cached_or_new({}, "orders").collect():  # expect: ACT004[warning]
    print(row)


# The rows of the caller, whatever another caller passed.
def tidy(df: DataFrame) -> DataFrame:
    return df.withColumn("a", F.trim("a"))


tidy(spark.table("orders").limit(5)).collect()
for row in tidy(spark.table("orders")).collect():  # expect: ACT004[warning]
    print(row)


# Grows with each round.
def pile(n: int) -> DataFrame:
    if n == 0:
        return spark.table("t").limit(1)
    return pile(n - 1).union(spark.table("t").limit(1))


for row in pile(100000).collect():  # expect: ACT004[warning]
    print(row)


# A body that says nothing.
def load(name: str) -> DataFrame: ...


for row in load("orders").collect():  # expect: ACT004[warning]
    print(row)


# Every version since the table was made.
def history(table, path: str) -> DataFrame:
    return table.forPath(spark, path).history()


for row in history(None, "/gold").collect():  # expect: ACT004[warning]
    print(row)

# Not the first row of each key.
w = Window.partitionBy("action").orderBy("ts")
numbered = spark.table("events").withColumn("n", F.row_number().over(w))
for row in numbered.filter("n > 1").collect():  # expect: ACT004[warning]
    print(row)
# Ties: every row can have rank 1.
tied = spark.table("events").withColumn("n", F.rank().over(w)).filter("n = 1")
for row in tied.collect():  # expect: ACT004[warning]
    print(row)
