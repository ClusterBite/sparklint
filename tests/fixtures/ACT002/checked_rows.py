from pyspark.sql import Row, SparkSession

spark = SparkSession.builder.getOrCreate()
orders = spark.table("orders")

# The code says which rows there are, or how many.
assert orders.orderBy("id").collect() == [Row(id=1), Row(id=2)]
rows = orders.collect()
assert len(rows) == 3
want = [(1, "a"), (2, "b")]
got = orders.select("id", "name").collect()
assert got == want
hand_made = spark.createDataFrame(want, ["id", "name"])
assert orders.collect() == hand_made.collect()


class OrdersTest:
    def test_orders(self):
        rows = spark.table("orders").collect()
        self.assertEqual(len(rows), 3)
        self.assertCountEqual(spark.table("orders").collect(), [(1, "a")])


# An emptiness check: every row comes along when it fails.
assert orders.collect() == []  # expect: ACT002
none = orders.collect()  # expect: ACT002
assert len(none) == 0

# Many rows, an unknown number, or both sides large.
many = orders.collect()  # expect: ACT002
assert len(many) == 2_000_000
some = orders.collect()  # expect: ACT002
assert len(some) == expected_number
assert orders.collect() == spark.table("copy").collect()  # expect: ACT002, ACT002

# Equal values fall together in a set: there may be any number of rows.
states = orders.select("state").collect()  # expect: ACT002
assert set(states) == {("open",), ("closed",)}

# One row is compared, or the code is ready for another number.
first = orders.collect()  # expect: ACT002
assert first[0] == (1, "a")
found = orders.collect()  # expect: ACT002
if len(found) == 1:
    print(found)
checked = orders.collect()  # expect: ACT002
if strict:
    assert len(checked) == 3
