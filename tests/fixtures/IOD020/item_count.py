from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Column lists held in names and spread with `*` are counted too.
ZCOLS = ["user_id", "event_type", "country", "device", "os"]
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(ZCOLS)  # expect: IOD020
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(*ZCOLS)  # expect: IOD020
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(  # expect: IOD020
    *["user_id", "event_type", "country", "device", "os"]
)
EXTRA = ["a", "b", "c", "d"]
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy("x", *EXTRA)  # expect: IOD020

# Few keys, or a count that is not known exactly: nothing.
FEW = ["user_id", "event_type"]
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(*FEW)
if flag:
    MAYBE = ["a", "b"]
else:
    MAYBE = ["a", "b", "c", "d", "e"]
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(MAYBE)
DeltaTable.forName(spark, "lake.events").optimize().executeZOrderBy(*cols)
