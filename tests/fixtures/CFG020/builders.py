from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.range(10)

# Table properties set through the writer V2 and Delta table builders.
df.writeTo("t10").tableProperty("delta.dataSkippingNumIndexedCols", "0").create()  # expect: CFG020 ~"dataSkippingNumIndexedCols = 0 writes no"
DeltaTable.create(spark).tableName("t12").property("delta.dataSkippingStatsColumns", "").execute()  # expect: CFG020

# Not reported.
df.writeTo("n7").tableProperty("delta.dataSkippingNumIndexedCols", "8").create()
DeltaTable.create(spark).tableName("n8").property("delta.dataSkippingStatsColumns", "ts,id").execute()
# A column list in the same chain wins over the count (Delta indexes exactly the listed columns).
(
    df.writeTo("n9")
    .tableProperty("delta.dataSkippingStatsColumns", "ts,id")
    .tableProperty("delta.dataSkippingNumIndexedCols", "0")
    .create()
)
