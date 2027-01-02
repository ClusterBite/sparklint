from functools import partial

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


class Tools:
    @staticmethod
    def ratio(s):
        return 0.5

    def size(self, s):
        return len(s)

    def text(self, s):
        return s.strip()

    def run(self):
        F.udf(self.size)  # expect: UDF006[warning]
        F.udf(self.text)
        # the declared type is there
        F.udf(self.size, "int")
        F.udf(lambda s: self.size(s))  # expect: UDF006[warning]
        F.udf(lambda s: self.text(s))


F.udf(Tools.ratio)  # expect: UDF006[warning]


def scale(k, x):
    return float(x) * k


def make_len():
    def inner(s):
        return len(s)

    return inner


def make_any(kind):
    if kind == "len":
        return make_len()
    return handlers[kind]  # noqa: F821


F.udf(partial(scale, 2.0))  # expect: UDF006[warning]
F.udf(make_len())  # expect: UDF006[warning]
# not known on every way
F.udf(make_any("len"))
