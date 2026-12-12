import dlt
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# A Lakeflow pipeline dataset's table_properties are table properties too.
@dlt.table(table_properties={"delta.dataSkippingNumIndexedCols": "0"})  # expect: CFG020
def wide_events():
    return spark.read.table("src")


@dlt.table(table_properties={"delta.dataSkippingNumIndexedCols": "8"})
def narrow_events():
    return spark.read.table("src")
