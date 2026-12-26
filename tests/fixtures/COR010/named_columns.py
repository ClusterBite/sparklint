from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

spark = SparkSession.builder.getOrCreate()
schema = StructType(
    [StructField("id", IntegerType()), StructField("name", StringType())]
)

# One schema for both frames, by name or written out twice.
new = spark.createDataFrame([(1, "a")], schema)
old = spark.createDataFrame([(2, "b")], schema)
new.union(old)
ddl_a = "id int, name string"
ddl_b = "ID INT, name STRING"
new.union(spark.createDataFrame([(3, "c")], ddl_a))
spark.createDataFrame([(3, "c")], ddl_a).union(
    spark.createDataFrame([(4, "d")], ddl_b)
)
# The nearest real one: the same names in another order.
new.union(spark.createDataFrame([("e", 5)], "name string, id int"))  # expect: COR010

# Rows name their columns.
first = [Row(id=1, name="a"), Row(id=2, name="b")]
second = [Row(id=3, name="c")]
turned = [Row(name="d", id=4)]
spark.createDataFrame(first).union(spark.createDataFrame(second))
spark.createDataFrame(first).union(spark.createDataFrame(turned))  # expect: COR010

# Selects of other frames that name the same columns in the same order.
flights = spark.table("flights")
src = flights.select(F.col("src").alias("City"), "Country")
dst = flights.select(F.col("dst").alias("City"), F.col("Country"))
src.union(dst)
flipped = flights.select("Country", F.col("dst").alias("City"))
src.union(flipped)  # expect: COR010

# An empty frame of the shape the aggregate has.
total = StructType([StructField("k", StringType()), StructField("total", IntegerType())])
out = spark.createDataFrame([], total)
out.union(flights.groupBy("k").agg(F.sum("v").alias("total")))
# A column with another name says nothing about the order; a name at another place does.
out.union(flights.groupBy("k").agg(F.sum("v")))
out.union(flights.groupBy("total").agg(F.sum("v").alias("k")))  # expect: COR010


def staged(updates: DataFrame, base: DataFrame, key: str) -> DataFrame:
    changed = (
        updates.alias("updates")
        .join(base.alias("base"), key)
        .selectExpr("NULL as mergeKey", "updates.*")
    )
    return changed.union(updates.selectExpr(f"{key} as mergeKey", "*"))


def staged_base(updates: DataFrame, base: DataFrame, key: str) -> DataFrame:
    changed = (
        updates.alias("updates")
        .join(base.alias("base"), key)
        .selectExpr("NULL as mergeKey", "base.*")
    )
    return changed.union(  # expect: COR010
        updates.selectExpr(f"{key} as mergeKey", "*")
    )


# Rows without names are given by position.
texts = spark.createDataFrame([("", 1.0)], ["text", "label"])
texts = texts.unionAll(spark.createDataFrame([(read_mail(), 1.0)]))
