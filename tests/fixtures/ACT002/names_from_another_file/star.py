"""Everything of another file."""

from common.tools import *


def values():
    orders.collect()  # expect: ACT002
    return session.table("a.b").collect()  # expect: ACT002


def functions():
    return load("a").collect()  # expect: ACT002


def of_a_class():
    return Job().frame.collect()  # expect: ACT002


class Load(Job):
    def of_the_base(self):
        return self.frame.collect()  # expect: ACT002


def says_nothing():
    return few().collect(), clean([1]).collect(), made.collect(), changed.collect()


def a_star_import_leaves_it_out():
    return _private.collect()


def its_own(orders):
    return orders.collect()
