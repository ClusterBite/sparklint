from common.tools import *


def numbered():
    return orders.withColumn("n", F.row_number().over(Window.orderBy("day")))  # expect: PRF005


def by_a_window_of_the_other_file():
    return orders.withColumn("n", F.row_number().over(newest))  # expect: PRF005


def in_groups():
    return orders.withColumn("n", F.row_number().over(per_user))
