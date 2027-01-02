from common.tools import F as fn, Window as W, orders


def numbered():
    return orders.withColumn("n", fn.row_number().over(W.orderBy("day")))  # expect: PRF005


def in_groups():
    return orders.withColumn("n", fn.row_number().over(W.partitionBy("user").orderBy("day")))
