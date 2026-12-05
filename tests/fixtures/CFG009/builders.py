from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.range(10)

OFF = "false"
KEY = "delta.autoOptimize.autoCompact"

# Writer V2 table properties.
df.writeTo("t1").tableProperty("delta.autoOptimize.optimizeWrite", "false").create()  # expect: CFG009 ~"delta.autoOptimize.optimizeWrite = false"
df.writeTo("t2").tableProperty("delta.autoOptimize.optimizeWrite", "false").tableProperty("delta.autoOptimize.autoCompact", "false").createOrReplace()  # expect: CFG009 ~"optimizeWrite, delta.autoOptimize.autoCompact = false"

# One finding per chain, on its last property call, also with steps in between.
(
    df.writeTo("t3")
    .tableProperty("delta.autoOptimize.optimizeWrite", "false")
    .partitionedBy("id")
    .tableProperty("delta.autoOptimize.autoCompact", "false")  # expect: CFG009
    .using("delta")
    .create()
)
df.writeTo("t4").tableProperty(KEY, OFF).append()  # expect: CFG009
df.writeTo("t5").tableProperty(property="delta.autoOptimize.autoCompact", value="false").create()  # expect: CFG009

# Delta Lake table builders.
DeltaTable.create(spark).tableName("t6").addColumn("id", "BIGINT").property("delta.autoOptimize.optimizeWrite", "false").execute()  # expect: CFG009
DeltaTable.createIfNotExists(spark).tableName("t7").property(key="Delta.AutoOptimize.AutoCompact", value="FALSE").execute()  # expect: CFG009 ~"delta.autoOptimize.autoCompact = false"
b = DeltaTable.createOrReplace(spark).tableName("t8")
b.property("delta.autoOptimize.autoCompact", "false")  # expect: CFG009
b.execute()

# Not reported: other values, other properties, unknown values, other classes,
# DataFrameWriter (v1) options.
df.writeTo("n1").tableProperty("delta.autoOptimize.optimizeWrite", "true").create()
df.writeTo("n2").tableProperty("delta.appendOnly", "false").create()


def n3(v):
    df.writeTo("n3").tableProperty("delta.autoOptimize.autoCompact", v).create()


class Thing:
    def property(self, k, v):
        return self

    def tableProperty(self, k, v):
        return self


Thing().property("delta.autoOptimize.autoCompact", "false")
Thing().tableProperty("delta.autoOptimize.autoCompact", "false")
df.write.option("delta.autoOptimize.autoCompact", "false").saveAsTable("n5")
