from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
TABLES = ["a", "b", "c"]
ENVS = ["dev", "prod"]


# A helper called from a loop inside a helper that is itself called in a loop:
# the counts multiply over both helper levels (3 tables x 2 environments).
def make(t):
    @dp.table(name=f"t_{t}")
    def tbl():
        return spark.readStream.table("bronze.events").where(f"kind = '{t}'")  # expect: DBX017 ~'by 6 pipeline datasets/flows: `f"t_{t}"` (6 from calls of `make`'


def build_all():
    for t in TABLES:
        make(t)


for e in ENVS:
    build_all()


# A helper defined and called inside the loop counts the loop once (2 datasets,
# under the threshold).
def outer():
    for t in ["x", "y"]:
        def make2():
            @dp.table(name=f"u_{t}")
            def tbl2():
                return spark.readStream.table("bronze.orders")
        make2()


outer()


# A dataset def followed by a `break` is defined once: 2 datasets in all.
for t in ["p", "q", "r"]:
    @dp.table(name=f"v_{t}")
    def tbl3():
        return spark.readStream.table("bronze.payments")
    break


@dp.table(name="v_other")
def tbl4():
    return spark.readStream.table("bronze.payments")


# A `while` loop around a dataset def generates an unknown number of datasets.
i = 0
while i < 3:
    @dp.table(name=f"w_{i}")
    def tbl5():
        return spark.readStream.table("bronze.clicks")  # expect: DBX017 ~'generated in a loop: `f"w_{i}"` (one per loop item'
    i += 1
