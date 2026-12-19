from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")


# An arm that returns: the rest of the function is the other path.
def early_return(flag):
    x = a.join(b, "k").groupBy("k").count()
    if flag:
        return x.count()
    return x.collect()


# An arm that raises.
def early_raise(flag):
    x = a.join(b, "k").groupBy("k").count()
    if flag:
        x.write.saveAsTable("bad")
        raise ValueError("stop")
    x.write.saveAsTable("good")


# If-expression arms.
def ternary(flag):
    y = a.join(b, "k").groupBy("k").count()
    n = y.count() if flag else y.collect()
    return n


# `continue`: the rest of the loop body is the other path.
def loop_continue(items):
    for i in items:
        z = a.join(b, "k").filter(f"k = {i}")
        if i:
            z.write.saveAsTable("t1")
            continue
        z.write.saveAsTable("t2")


# Trap: an arm that does not exit runs before the rest.
def arm_falls_through(flag):
    x = a.join(b, "k").groupBy("k").count()  # expect: PRF006
    if flag:
        x.write.saveAsTable("t1")
    x.collect()


# Trap: the exit sits in a nested block; the code after the outer `if` runs on both.
def nested_exit(flag, other):
    x = a.join(b, "k").groupBy("k").count()  # expect: PRF006
    if flag:
        if other:
            return x.count()
        x.show()
    x.collect()


# Trap: the other arm of an if/else with one returning arm, then the rest.
def else_then_rest(flag):
    x = a.join(b, "k").groupBy("k").count()  # expect: PRF006
    if flag:
        return None
    else:
        x.write.saveAsTable("t1")
    x.collect()


# Trap: both if-expression arms read the frame, plus one more read.
def ternary_then_read(flag):
    y = a.join(b, "k").groupBy("k").count()  # expect: PRF006
    n = y.count() if flag else y.first()
    y.write.saveAsTable("t")
    return n
