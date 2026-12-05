from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
x = "orders"

# A listing held in a name first is the same full listing.
shown = spark.sql("SHOW TABLES IN db")
c = shown.filter("tableName = 'orders'")  # expect: DBX016

tabs = spark.catalog.listTables("db")  # expect: DBX016
d = any(t.name == x for t in tabs)


def either(cond):
    listing = spark.sql("SHOW TABLES IN a") if cond else spark.sql("SHOW TABLES IN b")
    return listing.filter("tableName = 'orders'").count()  # expect: DBX016


# Not reported: a held catalog listing that is also used elsewhere (needed anyway),
# a pattern on one path, a parameter.
kept = spark.catalog.listTables("db")
print(len(kept))
k = any(t.name == x for t in kept)


def mixed(cond):
    listing = spark.sql("SHOW TABLES IN a") if cond else spark.sql("SHOW TABLES IN b LIKE 'o*'")
    return listing.filter("tableName = 'orders'").count()


def param(listing):
    return listing.filter("tableName = 'orders'").count()
