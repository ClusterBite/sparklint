"""Imported by name: values, functions, classes, modules."""

from common import reload_orders, sales, tools
from common.tools import Job, changed, few, load, made, only_when_run, orders
from common.tools import session as current


def values():
    orders.collect()  # expect: ACT002
    sales.collect()  # expect: ACT002
    return current.table("a.b").collect()  # expect: ACT002


def functions():
    reload_orders("a").collect()  # expect: ACT002
    return load("a").collect()  # expect: ACT002


def of_a_module():
    tools.orders.collect()  # expect: ACT002
    tools.session.table("a.b").collect()  # expect: ACT002
    return tools.load("a").collect()  # expect: ACT002


def of_a_class():
    return Job().frame.collect()  # expect: ACT002


def says_nothing():
    return few().collect(), made.collect(), changed.collect(), only_when_run.collect()
