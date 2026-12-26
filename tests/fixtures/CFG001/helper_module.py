"""Helpers other jobs import: what they print says nothing about those jobs."""


def session(spark):
    spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"compares runs"
    return spark


def show_plan(df):
    df.select("*").explain()


def show_long_plan(df):
    df.select("*").explain(True)
