from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
tables = spark.catalog.listTables("db")

# Consumed inside a first-match loop that breaks right after: once in all.
first = spark.table("events").filter("y > 1").cache()  # expect: PRF008 ~"consumed only once"
for t in tables:
    if t.name == "z":
        first.write.saveAsTable(t.name)
        break

# A retry loop runs the consumer once on success.
retried = spark.table("events").filter("y > 2").cache()  # expect: PRF008 ~"consumed only once"
for attempt in range(3):
    try:
        retried.write.saveAsTable("out")
        break
    except Exception:
        pass

# Consumed per iteration: reused.
reused = spark.table("events").filter("y > 3").cache()
for t in tables:
    reused.write.saveAsTable(t.name)
