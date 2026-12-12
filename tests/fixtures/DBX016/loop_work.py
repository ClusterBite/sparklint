from pyspark.sql import SparkSession
import pyspark.sql.functions as F

spark = SparkSession.builder.getOrCreate()
db = "sales"
name = "orders"
names = ["orders", "items"]

# Not reported: a listing held in a name, then looked up for many names in a loop
# (listed once, many lookups).
tables = spark.catalog.listTables(db)
for n in names:
    if n in [t.name for t in tables]:
        print(n)

rows = spark.sql("SHOW TABLES IN sales").collect()
for n in names:
    print(any(r.tableName == n for r in rows))

shown = spark.sql("SHOW TABLES IN sales")
for n in names:
    print(shown.filter(F.col("tableName") == n).count())

# Not reported: the loop does work for every table, the name test only singles one out.
for t in spark.catalog.listTables(db):
    if t.name == name:
        continue
    spark.sql(f"OPTIMIZE {db}.{t.name}")

for t in spark.catalog.listTables(db):
    if t.name == "audit":
        print("skip audit")
    else:
        spark.sql(f"OPTIMIZE {db}.{t.name}")

for t in spark.catalog.listTables(db):
    if t.name == name:
        print("target")
    print(t.name)

for t in spark.catalog.listTables(db):
    if t.name == name:
        print("target")
    elif t.tableType == "VIEW":
        print("view", t.name)

# Reported: only name tests, branches that skip rows, a held listing re-listed in the loop.
for t in spark.catalog.listTables(db):  # expect: DBX016[info]
    if t.isTemporary:
        continue
    if t.name == name:
        print("found")

for t in spark.catalog.listTables(db):  # expect: DBX016[info]
    if t.name == name:
        print("found")
        break
    else:
        pass

for n in names:
    listed = spark.catalog.listTables(db)  # expect: DBX016[warning]
    if any(t.name == n for t in listed):
        print(n)
