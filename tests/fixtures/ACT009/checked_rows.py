from pyspark.sql import Row, SparkSession

spark = SparkSession.builder.getOrCreate()
orders = spark.table("orders")

# The code says which rows there are, or how many.
assert sorted(r.id for r in orders.collect()) == [1, 2, 3]
assert len(orders.collect()) == 3

# An emptiness check, or many rows.
assert len(orders.collect()) == 0  # expect: ACT009
assert len(orders.collect()) == 2_000_000  # expect: ACT009
assert len(orders.collect()) >= 1  # expect: ACT009
