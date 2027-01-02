from delta.tables import DeltaTable
from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
stored = spark.table("sales_2015")


def load(path):
    return spark.read.parquet(path)


def load_day(path):
    return spark.read.parquet(path).select("id", "day")


def load_any(path, wide):
    if wide:
        return spark.read.parquet(path).select("id", "day")
    return spark.read.parquet(path)


# The same stored tables, however the read is written.
stored.union(spark.sql("SELECT * FROM sales_2016 WHERE y > 0 LIMIT 10"))  # expect: COR010[info]
stored.union(DeltaTable.forName(spark, "sales_2016").toDF())  # expect: COR010[info]
stored.union(spark.read.format("delta").load("/sales/2016"))  # expect: COR010[info]
stored.union(spark.sql("SELECT * FROM delta.`/sales/2016`"))  # expect: COR010[info]
load("/a").union(load("/b").filter("id > 1"))  # expect: COR010[info]

# Not as stored: the query or the function picks columns, on one way at least.
stored.union(spark.sql("SELECT *, 2016 AS y FROM sales_2016"))  # expect: COR010[warning]
stored.union(spark.sql("SELECT * FROM sales_2016 JOIN shops USING (shop)"))  # expect: COR010[warning]
stored.union(spark.sql("SELECT * FROM (SELECT y, id FROM sales_2016)"))  # expect: COR010[warning]
load("/a").union(load_day("/b"))  # expect: COR010[warning]
load("/a").union(load_any("/b", False))  # expect: COR010[warning]

# Kept in another way.
stored.union(load("/a"))  # expect: COR010[warning]
stored.union(spark.sql("SELECT * FROM parquet.`/a`"))  # expect: COR010[warning]

# A view made here is no stored table.
stored.groupBy("shop").count().createOrReplaceTempView("per_shop")
stored.union(spark.table("per_shop"))  # expect: COR010[warning]
stored.union(spark.sql("SELECT * FROM per_shop"))  # expect: COR010[warning]
stored.union(spark.sql("SELECT * FROM {counts}", counts=stored.select("y", "id")))  # expect: COR010[warning]
# The one view read twice.
spark.table("per_shop").union(spark.table("per_shop"))  # expect: COR010[info]


@dp.temporary_view()
def clean():
    return spark.readStream.table("raw")


@dp.temporary_view(name="fixed")
def repaired():
    return spark.readStream.table("raw_fixes").select("id", "y")


@dp.table()
def both():
    # Made above, not stored.
    return spark.readStream.table("clean").union(spark.readStream.table("fixed"))  # expect: COR010[warning]


@dp.table()
def stored_streams():
    return spark.readStream.table("raw").union(spark.readStream.table("raw_2015"))  # expect: COR010[info]
