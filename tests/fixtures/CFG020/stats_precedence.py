from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Session defaults: Delta copies both onto every new table, where a non-empty column
# list beats the count, so the count in force next to it is not reported.
spark.conf.set("spark.databricks.delta.properties.defaults.dataSkippingStatsColumns", "a,b")
spark.conf.set("spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols", "0")

# Same in one table-property statement.
spark.sql(
    "ALTER TABLE t SET TBLPROPERTIES ('delta.dataSkippingStatsColumns' = 'a,b', 'delta.dataSkippingNumIndexedCols' = '0')"
)

# Once the column list is unset, the count is reported again.
spark.conf.unset("spark.databricks.delta.properties.defaults.dataSkippingStatsColumns")
spark.conf.set("spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols", "0")  # expect: CFG020[warning]
