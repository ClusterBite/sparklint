# A repeat of the same value is no "set back later": both writes stay warnings.
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"Set back"
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[warning] !~"Set back"
