from pyspark import pipelines as dp
import dlt
import os
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

TABLES = ["a", "b", "c"]


# The documented factory pattern: a helper defines the dataset, a loop calls it.
def make_table(name):
    @dp.table(name=f"orders_{name}")
    def t():
        return spark.readStream.table("raw_orders_h").filter(f"kind = '{name}'")  # expect: DBX017 ~"3 from calls of `make_table`"


for n in TABLES:
    make_table(n)


# Called from a comprehension.
def make_view_table(name):
    @dp.table(name=name)
    def t():
        return spark.readStream.table("raw_comp")  # expect: DBX017 ~"3 pipeline datasets/flows"


[make_view_table(n) for n in TABLES]


# Called three times in a row.
def make_flow(target):
    @dp.append_flow(target=target)
    def f():
        return dlt.read_stream("raw_calls")  # expect: DBX017 ~"3 from calls of `make_flow`"


make_flow("x")
make_flow("y")
make_flow("z")


# Called in a loop over config of unknown length.
def make_cfg(name):
    @dlt.table(name=name)
    def t():
        return spark.readStream.table("raw_cfg")  # expect: DBX017 ~"one per call of `make_cfg`"


def build(conf):
    for name in conf["tables"]:
        make_cfg(name)


# ---- not reported

# The source is the helper's parameter: a different source per call.
def per_source(src):
    @dp.table(name=f"copy_{src}")
    def t():
        return spark.readStream.table(src)


for s in TABLES:
    per_source(s)


# Called twice: two datasets, below the threshold of 3.
def twice(name):
    @dp.table(name=name)
    def t():
        return spark.readStream.table("raw_twice")


twice("p")
twice("q")


# A helper this file never calls (another module may): its dataset counts once.
def uncalled(name):
    @dp.table(name=name)
    def t():
        return spark.readStream.table("raw_uncalled")


@dp.table
def uncalled_a():
    return spark.readStream.table("raw_uncalled")


# Passed to map(), not called: not counted.
def mapped(name):
    @dp.table(name=name)
    def t():
        return spark.readStream.table("raw_mapped")


list(map(mapped, TABLES))


# One-time backfill flows (once=True) run once and stop: two continuous streams.
@dp.append_flow(target="events_all", once=True)
def backfill_2024():
    return spark.readStream.table("raw_once")


@dp.append_flow(target="events_all", once=True)
def backfill_2025():
    return spark.readStream.table("raw_once")


@dp.table
def once_a():
    return spark.readStream.table("raw_once")


@dp.table
def once_b():
    return spark.readStream.table("raw_once")


# A temporary view runs inside each reader's query, not as a stream of its own.
@dp.temporary_view
def recent():
    return spark.readStream.table("raw_view")


@dlt.view
def recent_legacy():
    return spark.readStream.table("raw_view")


@dp.table
def view_a():
    return spark.readStream.table("raw_view")


@dp.table
def view_b():
    return dp.read_stream("recent")


# Alternative definitions of one dataset on if / else arms are one dataset.
if os.environ.get("ENV") == "dev":

    @dp.table(name="alt_t")
    def alt_dev():
        return spark.readStream.table("raw_alt").limit(10)

else:

    @dp.table(name="alt_t")
    def alt_prod():
        return spark.readStream.table("raw_alt")


@dp.table
def alt_other():
    return spark.readStream.table("raw_alt")


# ---- still reported

# once=False is a continuous flow.
@dp.append_flow(target="o", once=False)
def not_once():
    return spark.readStream.table("raw_not_once")  # expect: DBX017 ~"3 pipeline datasets/flows"


@dp.table
def not_once_a():
    return spark.readStream.table("raw_not_once")


@dp.table
def not_once_b():
    return spark.readStream.table("raw_not_once")
