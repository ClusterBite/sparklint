from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
BATCH = [("a", 1), ("b", 2)]


def test_what_is_made_of_a_counted_frame():
    out = spark.table("orders")
    assert out.count() == 3
    states = {r.state for r in out.select("state").collect()}
    late = out.where(F.col("late")).orderBy("id")
    for row in late.collect():
        print(row, states)


def test_counted_after_the_pull():
    out = spark.table("orders")
    by_id = {r.id: r for r in out.collect()}
    assert out.count() == len(BATCH)
    assert by_id[1].state == "open"


class OrdersTest:
    def test_unittest(self):
        out = spark.table("orders")
        self.assertEqual(out.count(), 3)
        for row in out.collect():
            print(row)


def test_more_rows_than_counted():
    out = spark.table("orders")
    assert out.count() == 3
    for row in out.select(F.explode("lines")).collect():  # expect: ACT004
        print(row)
    for row in out.join(spark.table("lines"), "id").collect():  # expect: ACT004
        print(row)


def test_no_number_or_not_always():
    out = spark.table("orders")
    assert out.count() == expected_number
    if strict:
        assert out.count() == 3
    for row in out.select("state").collect():  # expect: ACT004
        print(row)


def test_another_frame():
    out = spark.table("orders")
    assert out.count() == 3
    out = spark.table("lines")
    for row in out.select("state").collect():  # expect: ACT004
        print(row)
