spark.conf.set('spark.sql.autoBroadcastJoinThreshold', -1)  # expect: CFG002[info] later~"set back"
spark.conf.unset('spark.sql.autoBroadcastJoinThreshold')
