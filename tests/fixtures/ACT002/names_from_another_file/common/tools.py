"""What the other files import."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession, Window

session = SparkSession.builder.getOrCreate()
orders = session.table("orders")
_private = session.table("private")
changed = session.table("changed")
made = connect()


def load(name) -> DataFrame:
    return session.table(name)


def few():
    return session.table("orders").limit(3)


def clean(rows):
    return rows


def change():
    global changed
    changed = [1]


class Job:
    def __init__(self):
        self.frame = session.table("jobs")


if __name__ == "__main__":
    only_when_run = session.table("orders")
