"""The last `import *` that has a name decides."""

from common.tools import *
from common.older import *


def hidden():
    return orders.collect(), load("a").collect()


def still_there():
    return session.table("a.b").collect()  # expect: ACT002
