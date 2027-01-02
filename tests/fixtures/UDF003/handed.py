from functools import partial

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


class Scores:
    def total(self, xs):
        return sum(x * 2 for x in xs)

    @staticmethod
    def names(xs):
        return [x.upper() for x in xs]

    def weighted(self, xs):
        return sum(x * self.weight for x in xs)

    def words(self, text: str):
        return [c.upper() for c in text]

    def run(self):
        F.udf(self.total, "double")  # expect: UDF003 ~"F.aggregate()"
        F.udf(self.names, "array<string>")  # expect: UDF003
        F.udf(self.weighted, "double")
        # a string, not an array
        F.udf(self.words, "array<string>")


def shifted(by, xs):
    return [x + by for x in xs]


def make_max():
    def inner(xs):
        return max(xs)

    return inner


F.udf(partial(shifted, 3), "array<int>")
F.udf(make_max(), "int")  # expect: UDF003 ~"F.array_max()"
