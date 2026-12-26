from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, get_json_object

spark = SparkSession.builder.getOrCreate()
raw = spark.read.table("bronze.events")

# One select, four paths out of one column.
a = raw.select(
    "id",
    F.get_json_object("body", "$.user").alias("user"),  # expect: PRF054 ~"takes 4 paths" ~'"body"' help~"from_json"
    F.get_json_object(F.col("body"), "$.action").alias("action"),
    F.to_timestamp(F.get_json_object(raw.body, "$.ts")).alias("ts"),
    F.get_json_object(raw["body"], "$.device.os").cast("int").alias("os"),
)

# A chain of withColumn: Spark merges the projections, each call still parses.
b = (
    raw.withColumn("user", get_json_object(col("value").cast("string"), "$.user"))  # expect: PRF054 ~"takes 5 paths"
    .withColumn("action", get_json_object(col("value").cast("string"), "$.action"))
    .filter(get_json_object(col("value").cast("string"), "$.kind") == "click")
    .withColumns(
        {
            "ts": get_json_object(col("value").cast("string"), "$.ts"),
            "os": get_json_object(col("value").cast( "string"), "$.os"),
        }
    )
)


# coalesce over the places a change event keeps a field; keyword arguments.
def orders(df: DataFrame) -> DataFrame:
    return df.select(
        F.coalesce(
            F.get_json_object(col="payload", path="$.after.id"),  # expect: PRF054
            F.get_json_object("payload", "$.before.id"),
        ).alias("id"),
        F.coalesce(
            F.get_json_object("payload", "$.after.total"),
            F.get_json_object("payload", "$.before.total"),
        ).alias("total"),
    )


# Two columns, each with its own finding.
c = raw.select(
    F.get_json_object("k", "$.a"),  # expect: PRF054 ~'"k"'
    F.get_json_object("k", "$.b"),
    F.get_json_object("k", "$.c"),
    F.get_json_object("k", "$.d"),
    F.get_json_object("v", "$.a"),  # expect: PRF054 ~'"v"'
    F.get_json_object("v", "$.b"),
    F.get_json_object("v", "$.c"),
    F.get_json_object("v", "$.d"),
)

# The column is passed on, then written again: the four before that count.
d = (
    raw.select("body", F.get_json_object("body", "$.a").alias("a"))  # expect: PRF054 ~"takes 4 paths"
    .withColumn("b", F.get_json_object("body", "$.b"))
    .withColumn("c", F.get_json_object("body", "$.c"))
    .withColumn("body", F.get_json_object("body", "$.rest"))
    .withColumn("e", F.get_json_object("body", "$.e"))
)
