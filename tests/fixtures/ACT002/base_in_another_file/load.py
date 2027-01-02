"""Members of classes whose base is in another file."""

from copies.one import Copied
from jobs import Base
from jobs.base import Job
from jobs.middle import Middle
from other_package import Foreign


class Load(Job):
    def attribute(self):
        return self.spark.table("a.b").collect()  # expect: ACT002

    def annotated_method(self):
        return self.read().collect()  # expect: ACT002

    def plain_method(self):
        return self.plain().collect()  # expect: ACT002

    def read_property(self):
        return self.session.table("a.b").collect()  # expect: ACT002

    def annotated_member(self):
        return self.source.collect()  # expect: ACT002

    def of_super(self):
        return super().plain().collect()  # expect: ACT002

    def rows_of_a_method_that_can_be_replaced(self):
        return self.cleaned().collect()  # expect: ACT002

    def few_rows(self):
        return self.few().collect(), self.sample.collect()

    def says_nothing(self):
        return self.target.count("a"), self.run().count("a")


class Through(Middle):
    def two_files_up(self):
        return self.spark.table("a.b").collect()  # expect: ACT002


class FromPackage(Base):
    def handed_on_by_the_package(self):
        return self.spark.table("a.b").collect()  # expect: ACT002


class Own(Job):
    def __init__(self):
        self.source = [1, 2]
        self.spark = connect()

    def plain(self):
        return Rows()

    def own_comes_first(self):
        return self.source.count(1), self.spark.table("a.b").collect(), self.plain().collect()


class Unknown(Foreign):
    def base_out_of_sight(self):
        return self.spark.table("a.b").collect(), self.thing.collect()


class Copy(Copied):
    def both_copies_agree(self):
        return self.both.collect()  # expect: ACT002

    def they_do_not(self):
        return self.differs.collect()


def of_a_class_here(spark):
    return Load(spark).plain().collect()  # expect: ACT002


def of_an_imported_class(spark):
    job = Middle(spark)
    return job.plain().collect()  # expect: ACT002


def of_an_unknown_class(spark):
    return Foreign(spark).plain().collect()
