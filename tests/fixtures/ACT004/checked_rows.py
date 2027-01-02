from pyspark.sql import Row, SparkSession

spark = SparkSession.builder.getOrCreate()
orders = spark.table("orders")

# The code says which rows there are, or how many.
assert [r.id for r in orders.collect()] == [1, 2, 3]
rows = orders.collect()
assert len(rows) == 3
for row in rows:
    print(row)

# A set of the values says nothing about the number of rows, nor do rows left out.
assert {r.state for r in orders.collect()} == {"open"}  # expect: ACT004
assert [r.id for r in orders.collect() if r.state == "open"] == [1]  # expect: ACT004
