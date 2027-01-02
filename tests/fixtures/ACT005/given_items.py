# A loop over a parameter is as long as the lists the calls in this file hand it.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
events = spark.table("events")


class Checks:
    # Two items at most: a small loop.
    def few(self, names):
        for n in names:
            events.where(events.kind == n).count()  # expect: ACT005[info]

    # Something else may call it with a long list.
    def handed_on(self, names):
        for n in names:
            events.where(events.kind == n).count()  # expect: ACT005[warning]

    # One call is not counted.
    def any_length(self, names):
        for n in names:
            events.where(events.kind == n).count()  # expect: ACT005[warning]

    def run(self, given):
        self.few(["a", "b"])
        self.few(names=["c"])
        self.handed_on(["a", "b"])
        given.each(self.handed_on)
        self.any_length(["a", "b"])
        self.any_length(given)
