"""Members a class has from its base, its body, `cls`, a property or `super()`."""

import unittest
from dataclasses import dataclass
from functools import cached_property

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from jobs import Job


class Base:
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.out = None

    def raw(self):
        return self.spark.table("a.b")

    @staticmethod
    def fixed(spark: SparkSession):
        return spark.table("a.b")

    @property
    def orders(self):
        return self.spark.table("a.orders")


class Child(Base):
    def attribute(self):
        return self.spark.table("a.b").collect()  # expect: ACT002

    def method(self):
        return self.raw().collect()  # expect: ACT002

    def read_property(self):
        return self.orders.collect()  # expect: ACT002

    def static(self):
        return self.fixed(self.spark).collect()  # expect: ACT002

    def raw_again(self):
        return super().raw().collect()  # expect: ACT002


class Grandchild(Child):
    def __init__(self, spark):
        super().__init__(spark)
        self.df = self.spark.table("a.b")

    def from_inherited(self):
        return self.df.collect()  # expect: ACT002


class InTheBody:
    spark = SparkSession.builder.getOrCreate()
    df = None

    def session(self):
        return self.spark.table("a.b").collect()  # expect: ACT002

    def filled_later(self):
        return self.df.collect()  # expect: ACT002

    def fill(self):
        self.df = self.spark.table("a.b")


@dataclass
class Annotated:
    df: DataFrame
    small: DataFrame = None

    def frame(self):
        return self.df.collect()  # expect: ACT002


class Cached:
    def __init__(self, spark: SparkSession):
        self._spark = spark

    @cached_property
    def df(self):
        return self._spark.table("a.b")

    def rows(self):
        return self.df.collect()  # expect: ACT002


class TestJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder.getOrCreate()
        cls.big = cls.spark.table("a.b")
        cls.hand_made = cls.spark.createDataFrame([(1, "a")], ["id", "name"])

    def test_big(self):
        self.assertEqual(self.big.collect(), [])  # expect: ACT002

    # A few written rows.
    def test_hand_made(self):
        self.assertEqual(self.hand_made.collect(), [])


def outside(spark: SparkSession):
    Base.fixed(spark).collect()  # expect: ACT002
    return Grandchild(spark).df.collect()  # expect: ACT002


# ---- not known, or something else


class OwnAnswer(Base):
    """What the class sets or defines itself wins."""

    def __init__(self, source):
        self.spark = source.open()

    def raw(self):
        return pd.DataFrame()

    @property
    def orders(self):
        return [1, 2]

    def quiet(self):
        self.spark.table("a.b").collect()
        self.raw().collect()
        self.orders.collect()


class Shared:
    def __init__(self, spark: SparkSession):
        self.data = spark.table("a.b")

    def quiet(self):
        return self.data.collect()


class SharedLocal(Shared):
    """`self` in Shared can be one of these."""

    def __init__(self):
        self.data = pd.DataFrame()


class NoValue(Base):
    class table:
        pass

    def quiet(self):
        self.out.collect()
        self.table.collect()
        self.raw.collect()


class FromElsewhere(Job):
    def quiet(self):
        return self.anything.collect()


class FewRows(Base):
    def __init__(self, spark: SparkSession):
        super().__init__(spark)
        self.top = self.raw().limit(10)


class FewRowsChild(FewRows):
    def quiet(self):
        return self.top.collect()
