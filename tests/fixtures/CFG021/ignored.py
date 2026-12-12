from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

OPT = "org.apache.spark.sql.catalyst.optimizer."

# Short names: Spark compares full class names, so these exclude nothing.
spark.conf.set("spark.sql.optimizer.excludedRules", "ConstantFolding")  # expect: CFG021 ~"only rules Spark does not exclude (ConstantFolding)"
spark.sql("SET spark.sql.adaptive.optimizer.excludedRules = AQEPropagateEmptyRelation")  # expect: CFG021 ~"does not exclude"

# Rules the main optimizer never excludes.
spark.conf.set(  # expect: CFG021 ~"(RewritePredicateSubquery, NormalizeFloatingNumbers)"
    "spark.sql.optimizer.excludedRules",
    "org.apache.spark.sql.catalyst.optimizer.RewritePredicateSubquery,"
    "org.apache.spark.sql.catalyst.optimizer.NormalizeFloatingNumbers",
)

# Mixed: only the rule really excluded is named.
spark.conf.set(  # expect: CFG021 ~"(PushDownPredicates) for every query" !~"ConstantFolding"
    "spark.sql.optimizer.excludedRules",
    "ConstantFolding, org.apache.spark.sql.catalyst.optimizer.PushDownPredicates",
)

# The adaptive optimizer keeps no rule list of its own: a full name there is excluded.
spark.conf.set(  # expect: CFG021 ~"turns off"
    "spark.sql.adaptive.optimizer.excludedRules",
    "org.apache.spark.sql.catalyst.optimizer.RewritePredicateSubquery",
)
