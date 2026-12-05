from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
dt = DeltaTable.forName(spark, "t")

# The OPTIMIZE builder written inline and held in a name: one answer
dt.optimize().where("d = 1").executeZOrderBy("a", "b", "c", "d", "e", "f")  # expect: IOD020

opt = dt.optimize().where("d = 1")
opt.executeZOrderBy("a", "b", "c", "d", "e", "f")  # expect: IOD020

# Held, then filtered again
base = dt.optimize()
base.where("d = 2").executeZOrderBy("a", "b", "c", "d")  # expect: IOD020

# Both arms of an if-expression are OPTIMIZE builders
day = dt.optimize().where("d = 3") if spark else dt.optimize()
day.executeZOrderBy("a", "b", "c", "d")  # expect: IOD020


# Not every path is an OPTIMIZE builder on a DeltaTable
class Maint:
    def executeZOrderBy(self, *cols):
        return cols


other = dt.optimize() if spark else Maint()
other.executeZOrderBy("a", "b", "c", "d")

# Within the limit through a name
small = dt.optimize()
small.executeZOrderBy("a", "b")
