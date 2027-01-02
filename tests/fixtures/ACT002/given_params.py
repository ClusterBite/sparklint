# A parameter is a DataFrame when the calls in this file hand it one, however they are
# written: by name, as a method, through another name, to a constructor.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
sales = spark.table("sales")


def by_name(d):
    return [r.a for r in d.collect()]  # expect: ACT002


by_name(d=sales)


def keyword_only(name, *, d):
    return [r.a for r in d.collect()]  # expect: ACT002


keyword_only("x", d=sales)


def other_order(d, name="x"):
    return [r.a for r in d.collect()]  # expect: ACT002


other_order(name="y", d=sales)


class Job:
    def method(self, d):
        return [r.a for r in d.collect()]  # expect: ACT002

    @staticmethod
    def static(d):
        return [r.a for r in d.collect()]  # expect: ACT002

    @classmethod
    def of_class(cls, d):
        return [r.a for r in d.collect()]  # expect: ACT002

    def from_outside(self, d):
        return [r.a for r in d.collect()]  # expect: ACT002

    def _handed_on(self, d):
        return [r.a for r in d.collect()]  # expect: ACT002

    def hands_on(self, d):
        return self._handed_on(d)

    def run(self):
        x = spark.table("t")
        self.method(x)
        Job.static(x)
        self.of_class(d=x)
        self.hands_on(x)


job = Job()
job.from_outside(sales)


class Report:
    def __init__(self, d):
        self.d = d

    def rows(self):
        return [r.a for r in self.d.collect()]  # expect: ACT002


Report(d=sales).rows()


# Most decorators hand the arguments on.
@timing
def decorated(d):
    return [r.a for r in d.collect()]  # expect: ACT002


decorated(d=sales)


# Two sessions made in one list.
def rows(session, sql):
    return [r.a for r in session.sql(sql).collect()]  # expect: ACT002


def compare(spark, other, sql):
    return rows(spark, sql) == rows(other, sql)


spark_a, spark_b = [SparkSession.builder.remote(u).create() for u in ("sc://a", "sc://b")]
compare(spark_a, spark_b, "SELECT a FROM t")


# ---- not reported

# Nothing says what `gc` is.
class Unknown:
    def rows(self, d):
        return [r.a for r in d.collect()]

    def run(self, gc):
        self.rows(gc)


# A derived class has its own: the call may run that one.
class Base:
    def rows(self, d):
        return [r.a for r in d.collect()]

    def run(self):
        self.rows(sales)


class Derived(Base):
    def rows(self, d):
        return []


# A frame and something else.
class Two:
    def rows(self, d):
        return [r.a for r in d.collect()]

    def run(self):
        self.rows(sales)
        self.rows(3)


# The parameter says what it is.
class Says:
    def annotated(self, d: str):
        return [r.a for r in d.collect()]

    def by_default(self, d=3):
        return [r.a for r in d.collect()]

    def run(self):
        self.annotated(sales)
        self.by_default(sales)


# Spark calls it with the values of a column.
def of_values(d):
    return [r.a for r in d.collect()]


in_spark = F.udf(of_values)
of_values(d=sales)


# Another object with a method of that name.
class Named:
    def rows_of(self, d):
        return [r.a for r in d.collect()]


def other_object(named):
    named.rows_of(sales)


# Only the name says that `input_df` is a frame; nothing in this file sets it.
class Model:
    def predict(self, d):
        return [r.a for r in d.collect()]


Model().predict(input_df)


# `**options` can hold any argument.
def from_options(d=None):
    return [r.a for r in d.collect()]


from_options(**{"d": sales})
