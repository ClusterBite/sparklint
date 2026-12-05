from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.range(10)

# Table properties set through the writer V2 and Delta table builders.
DeltaTable.create(spark).tableName("t9").property("delta.enableDeletionVectors", "false").execute()  # expect: CFG019
w = df.writeTo("t11")
w.tableProperty("delta.enableDeletionVectors", "false")  # expect: CFG019
w.create()

# Not reported.
df.writeTo("n1").tableProperty("delta.enableDeletionVectors", "true").create()
DeltaTable.create(spark).tableName("n2").property("delta.appendOnly", "false").execute()
