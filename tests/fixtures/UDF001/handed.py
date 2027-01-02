from functools import partial

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


class Tools:
    sep = ","

    @staticmethod
    def up(s):
        return s.upper()

    @classmethod
    def low(cls, s):
        return s.lower()

    def trim(self, s):
        return s.strip()

    def parts(self, s):
        return s.split(self.sep)

    def label(self):
        return "x".upper()

    def run(self, df):
        trim = F.udf(self.trim)  # expect: UDF001 ~"F.trim()"
        up = F.udf(self.up, "string")  # expect: UDF001 ~"F.upper()"
        # reads the object: not only the built-in
        parts = F.udf(self.parts, "array<string>")
        # nothing is left for Spark to pass
        label = F.udf(self.label, "string")
        return df.select(trim("a"), up("a"), parts("a"), label())

    @classmethod
    def lower(cls):
        return F.udf(cls.low, "string")  # expect: UDF001


# Through the class and through an instance.
F.udf(Tools.up, "string")  # expect: UDF001
F.udf(Tools.low, "string")  # expect: UDF001
tools = Tools()
F.udf(tools.trim, "string")  # expect: UDF001
spark.udf.register("trim", tools.trim)  # expect: UDF001


# A derived class has its own: which one runs is not known.
class Base:
    def clean(self, s):
        return s.strip()

    def run(self):
        return F.udf(self.clean, "string")


class Derived(Base):
    def clean(self, s):
        return self.lookup(s)


# An attribute of the instance hides the method.
class Given:
    def __init__(self, clean):
        self.clean = clean

    def clean(self, s):
        return s.strip()

    def run(self):
        return F.udf(self.clean, "string")


# A decorator may change the method.
class Logged:
    @logged  # noqa: F821
    def clean(self, s):
        return s.strip()

    def run(self):
        return F.udf(self.clean, "string")


def pad(s, width):
    return s.zfill(width)


def starts(prefix, s):
    return s.startswith(prefix)


def upper(s):
    return s.upper()


F.udf(partial(upper), "string")  # expect: UDF001
# A value the driver fills in is no column (and no literal).
F.udf(partial(pad, width=5), "string")
F.udf(partial(starts, "a"), "boolean")


# A function made by a function.
def make_upper():
    def inner(s):
        return s.upper()

    return inner


def make_lower(flag):
    if flag:
        return lambda s: s.lower()
    return None


def make_split(sep):
    return lambda s: s.split(sep)


F.udf(make_upper(), "string")  # expect: UDF001
clean = make_upper()
F.udf(clean, "string")  # expect: UDF001
# None on one way, or a value only the maker knows
F.udf(make_lower(True), "string")
F.udf(make_split(","), "array<string>")

# Both arms the same built-in, or not.
F.udf(upper if clean else Tools.up, "string")  # expect: UDF001
F.udf(upper if clean else Tools.low, "string")
