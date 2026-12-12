import dlt
from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

LEGACY = {"delta.enableDeletionVectors": "false"}


# Lakeflow pipeline datasets: table_properties set on the decorator or the call.
@dlt.table(table_properties={"delta.enableDeletionVectors": "false"})  # expect: CFG019
def bronze():
    return spark.read.table("src")


@dp.table(name="silver", table_properties={"quality": "silver", "delta.enableDeletionVectors": "false"})  # expect: CFG019
def silver():
    return spark.read.table("bronze")


@dp.materialized_view(table_properties=LEGACY)  # expect: CFG019
def gold():
    return spark.read.table("silver")


dlt.create_streaming_table("events", table_properties={"delta.enableDeletionVectors": "false"})  # expect: CFG019
dlt.create_streaming_live_table(name="old", table_properties={"delta.enableDeletionVectors": "false"})  # expect: CFG019
dp.create_target_table("older", table_properties={"delta.enableDeletionVectors": "false"})  # expect: CFG019
dp.create_table("managed", table_properties={"delta.enableDeletionVectors": "false"})  # expect: CFG019


# Not reported: enabled, other properties, unknown values, not a pipeline call.
@dlt.table(table_properties={"delta.enableDeletionVectors": "true"})
def kept():
    return spark.read.table("src")


@dlt.table(table_properties={"pipelines.reset.allowed": "false"})
def no_reset():
    return spark.read.table("src")


@dlt.view(comment="views take no table properties")
def v():
    return spark.read.table("src")


def build(table_properties=None):
    return table_properties


build(table_properties={"delta.enableDeletionVectors": "false"})
