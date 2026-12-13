from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
orders = spark.read.table("orders")
customers = spark.read.table("customers")

# The hint name read as exact text: `+` of constants, an f-string with constant holes.
KIND = "shuffle_replicate"
j1 = orders.join(customers.hint(KIND + "_nl"), "customer_id")  # expect: PRF036
j2 = orders.join(customers.hint(f"{KIND}_nl"), "customer_id")  # expect: PRF036
j4 = orders.join(customers.hint(name="shuffle_replicate_nl"), "customer_id")  # expect: PRF036


# A hole holding a parameter is unknown.
def join(kind):
    return orders.join(customers.hint(f"{kind}_nl"), "customer_id")
