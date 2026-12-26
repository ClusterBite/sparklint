from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

spark = SparkSession.builder.getOrCreate()
col = F.col("a")
schema = StructType()
reader = spark.read
frame = spark.range(3)
names = ["a"]

# Every value here reaches itself through the loop: reading it must end.
for part in parts:
    col = col.cast("int")
    col = col.alias(col)
    schema = schema.add("x", "int")
    reader = reader.option("a", part)
    names = [*names, "b"]
    frame = frame.join(frame.select("id", col), "id").select(*frame.columns)
    frame.union(frame)
    held = spark.createDataFrame(rows, held).schema
    df = df[df["x"] > 1]
    df = df.schema[0]
    if part:
        df = df.cols.cast(1)
    df = df.select(names)
    other = other.filter("a").select(part)
    reader.load("p").union(spark.createDataFrame([], schema))  # expect: COR010
