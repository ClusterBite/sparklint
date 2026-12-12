# Databricks notebook source
sc.setLogLevel("WARN")  # expect: DBX001
v = sc.version  # expect: DBX001
name = sc.appName  # expect: DBX001
cores = sc.defaultParallelism  # expect: DBX001
