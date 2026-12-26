from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType

spark = SparkSession.builder.getOrCreate()
S = StructType([StructField("a", StringType()), StructField("b", StringType())])
T = StructType([StructField("b", StringType()), StructField("a", StringType())])

# The format and the schema as arguments of load(), an older provider name.
spark.read.load("x", "text").union(spark.read.text("y"))
spark.read.load("x", format="text").union(spark.read.text("y"))
spark.read.format("org.apache.spark.sql.execution.datasources.text.TextFileFormat").load("x").union(spark.read.text("y"))
spark.read.load("x", "csv", S).union(spark.read.csv("y", S))
spark.read.load("x", "csv", S).union(spark.read.csv("y", T))  # expect: COR010
# A base path adds the partition columns.
spark.read.option("basePath", "/d").text("/d/k=1").union(spark.read.text("y"))  # expect: COR010


# A reader in a name, the frames too: read while the file is still being walked.
def named():
    reader = spark.read.schema(S)
    left = reader.csv("x")
    right = reader.json("y")
    return left.union(right)


def named_apart():
    reader = spark.read.schema(S)
    reader.schema(T)
    left = reader.csv("x")
    return left.union(spark.read.csv("y", S))  # expect: COR010


def picked(flag):
    reader = spark.read.schema(S) if flag else spark.read.schema(T)
    left = reader.csv("x")
    return left.union(spark.read.csv("y", S))  # expect: COR010


# Kafka: `includeHeaders` adds a column.
HEADERS = "includeHeaders"
with_headers = spark.read.format("kafka").option("subscribe", "a").option(HEADERS, "true").load()
plain = spark.read.format("kafka").option("subscribe", "b").load()
without = spark.read.format("kafka").options(**{"includeHeaders": "false"}).load()
with_headers.union(plain)  # expect: COR010
without.union(plain)
with_headers.union(spark.read.format("kafka").options(includeHeaders=True).load())


def opaque(settings):
    some = spark.read.format("kafka").options(**settings).load()
    return some.union(plain)  # expect: COR010
