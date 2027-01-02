from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

rows = df.collect()

# Not reported: a few of the pulled rows (bounded slices, from either end).
for r in rows[:3]:
    print(r)
for r in rows[-3:]:
    print(r)
for r in rows[-5:-1]:
    print(r)

# Reported: slices that keep all rows but a few, or every other row (one pull each: a
# second loop over the same rows is not reported).
for r in rows[:-1]:  # expect: ACT004
    print(r)
rows = df.collect()
for r in rows[2:]:  # expect: ACT004
    print(r)
rows = df.collect()
for r in rows[::2]:  # expect: ACT004
    print(r)
