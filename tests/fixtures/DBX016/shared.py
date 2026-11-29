from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

name = "orders"
names = ["orders", "customers"]

# SHOW TABLES rows through a name read only by the lookup.
rows = spark.sql("SHOW TABLES IN sales").collect()  # expect: DBX016
if name in [r.tableName for r in rows]:
    pass

# Through list(..) / sorted(..) wraps.
if name in [r.tableName for r in list(spark.sql("SHOW TABLES").toLocalIterator())]:  # expect: DBX016
    pass
found = any(r.tableName == name for r in sorted(spark.sql("SHOW TABLES IN sales").collect()))  # expect: DBX016

# for-loop over the named rows.
listed = spark.sql("SHOW SCHEMAS").collect()  # expect: DBX016
for r in listed:
    if r.namespace == "sales":
        print("found")

# The rows are also used elsewhere: the listing is needed anyway.
all_rows = spark.sql("SHOW TABLES IN sales").collect()
print(len(all_rows))
if name in [r.tableName for r in all_rows]:
    pass

# SQL filter text: either order, null-safe equality.
a = spark.sql("SHOW TABLES IN sales").where("'orders' = tableName").collect()  # expect: DBX016
b = spark.sql("SHOW TABLES IN sales").where("tableName <=> 'orders'").collect()  # expect: DBX016
c = spark.sql("SHOW TABLES IN sales").filter("NOT (`tableName` = 'tmp')").collect()  # expect: DBX016

# ... but not text inside strings or comments.
d = spark.sql("SHOW TABLES IN sales").where("isTemporary = false -- tableName = 'x'\n").collect()
e = spark.sql("SHOW TABLES IN sales").where("database = 'tableName = x'").collect()

# Column conditions: the column read, not the source text.
tableName = "orders"
f = spark.sql("SHOW TABLES IN sales").filter(F.col("tableName") == tableName).collect()  # expect: DBX016
g = spark.sql("SHOW TABLES IN sales").filter(F.col("tableName").eqNullSafe(name)).collect()  # expect: DBX016
h = spark.sql("SHOW TABLES IN sales").filter(F.col("isTemporary") == F.lit("tableName")).collect()
