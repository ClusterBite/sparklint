from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

import jsontools
from jsontools import get_json_object

spark = SparkSession.builder.getOrCreate()
raw = spark.read.table("bronze.events")

# Three paths out of one column.
a = raw.select(
    F.get_json_object("body", "$.a"),
    F.get_json_object("body", "$.b"),
    F.get_json_object("body", "$.c"),
)

# Four calls, three different paths.
KIND = "$.c"
b = raw.filter(F.get_json_object("body", "$.c") == "x").select(
    F.get_json_object("body", "$.a"),
    F.get_json_object("body", "$.b"),
    F.get_json_object("body", KIND),
)

# Four paths over two columns.
c = raw.select(
    F.get_json_object("k", "$.a"),
    F.get_json_object("k", "$.b"),
    F.get_json_object("v", "$.a"),
    F.get_json_object("v", "$.b"),
)

# Parsed once.
schema = StructType([StructField(n, StringType()) for n in ("a", "b", "c", "d")])
d = raw.select(F.from_json("body", schema).alias("j")).select("j.a", "j.b", "j.c", "j.d")
e = raw.select(F.json_tuple("body", "a", "b", "c", "d"))

# A few rows.
f = raw.limit(20).select(
    F.get_json_object("body", "$.a"),
    F.get_json_object("body", "$.b"),
    F.get_json_object("body", "$.c"),
    F.get_json_object("body", "$.d"),
)

# Another library's function, and a select() that is not Spark's.
g = raw.select(
    get_json_object("body", "$.a"),
    get_json_object("body", "$.b"),
    get_json_object("body", "$.c"),
    get_json_object("body", "$.d"),
)
h = jsontools.Query().select(
    F.get_json_object("body", "$.a"),
    F.get_json_object("body", "$.b"),
    F.get_json_object("body", "$.c"),
    F.get_json_object("body", "$.d"),
)

# The column is another one from the second step on: two paths out of each.
i = (
    raw.withColumn("kind", F.get_json_object("body", "$.kind"))
    .withColumn("body", F.get_json_object("body", "$.payload"))
    .withColumn("a", F.get_json_object("body", "$.a"))
    .withColumn("b", F.get_json_object("body", "$.b"))
)
j = raw.select(
    F.get_json_object("body", "$.kind").alias("kind"),
    F.get_json_object("body", "$.payload").alias("body"),
).select(F.get_json_object("body", "$.a"), F.get_json_object("body", "$.b"))
