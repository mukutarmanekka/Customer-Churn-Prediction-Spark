from pyspark.sql import functions as F


def build_cohort_features(spark, labels_path, transactions_path, members_path, cutoff):
    """Build the shared 20-feature contract using only records available by cutoff."""
    labels = (spark.read.option("header", True).option("inferSchema", True).csv(labels_path)
              .select("msno", F.col("is_churn").cast("double").alias("label"))
              .dropna(subset=["msno", "label"]).dropDuplicates(["msno"]))

    tx = (spark.read.option("header", True).option("inferSchema", True).csv(transactions_path)
          .join(labels.select("msno"), "msno", "left_semi")
          .withColumn("transaction_date", F.to_date(F.col("transaction_date").cast("string"), "yyyyMMdd"))
          .withColumn("membership_expire_date", F.to_date(F.col("membership_expire_date").cast("string"), "yyyyMMdd"))
          .filter(F.col("transaction_date").isNotNull() & (F.col("transaction_date") <= F.lit(cutoff)))
          .withColumn("payment_plan_days", F.col("payment_plan_days").cast("double"))
          .withColumn("plan_list_price", F.col("plan_list_price").cast("double"))
          .withColumn("actual_amount_paid", F.col("actual_amount_paid").cast("double"))
          .withColumn("is_auto_renew", F.col("is_auto_renew").cast("double"))
          .withColumn("is_cancel", F.col("is_cancel").cast("double"))
          .withColumn("payment_method_id", F.col("payment_method_id").cast("double")))

    tx = tx.withColumn("days_from_cutoff", F.datediff(F.lit(cutoff), F.col("transaction_date")))
    tx = tx.withColumn("recent_30", (F.col("days_from_cutoff") <= 30).cast("int"))
    tx = tx.withColumn("recent_90", (F.col("days_from_cutoff") <= 90).cast("int"))
    tx = tx.withColumn("recent_180", (F.col("days_from_cutoff") <= 180).cast("int"))

    agg = tx.groupBy("msno").agg(
        F.count("*").alias("transaction_count"),
        F.sum("actual_amount_paid").alias("lifetime_amount_paid"),
        F.avg("actual_amount_paid").alias("avg_amount_paid"),
        F.avg("plan_list_price").alias("avg_plan_price"),
        F.avg("payment_plan_days").alias("avg_plan_days"),
        F.avg("is_auto_renew").alias("auto_renew_rate"),
        F.avg("is_cancel").alias("cancel_rate"),
        F.min("days_from_cutoff").alias("days_since_last_transaction"),
        F.sum("recent_30").alias("transactions_last_30d"),
        F.sum("recent_90").alias("transactions_last_90d"),
        F.sum("recent_180").alias("transactions_last_180d"),
        F.sum(F.when(F.col("recent_90") == 1, F.col("actual_amount_paid")).otherwise(0)).alias("amount_last_90d"),
        F.max_by("payment_method_id", "transaction_date").alias("last_payment_method"),
        F.max_by("is_auto_renew", "transaction_date").alias("last_auto_renew"),
        F.max_by("is_cancel", "transaction_date").alias("last_cancel"),
        F.max("membership_expire_date").alias("latest_expiry_date")
    )

    members = (spark.read.option("header", True).option("inferSchema", True).csv(members_path)
               .select("msno", "city", "bd", "gender", "registered_via", "registration_init_time")
               .dropDuplicates(["msno"])
               .withColumn("registration_date", F.to_date(F.col("registration_init_time").cast("string"), "yyyyMMdd"))
               .withColumn("registration_days", F.datediff(F.lit(cutoff), F.col("registration_date")))
               .withColumn("bd", F.col("bd").cast("double"))
               .withColumn("bd", F.when((F.col("bd") >= 10) & (F.col("bd") <= 100), F.col("bd")).otherwise(None))
               .withColumn("city", F.col("city").cast("double"))
               .withColumn("registered_via", F.col("registered_via").cast("double"))
               .withColumn("gender_code", F.when(F.col("gender") == "male", 1.0)
                           .when(F.col("gender") == "female", 2.0).otherwise(0.0))
               .select("msno", "city", "bd", "registered_via", "gender_code", "registration_days"))

    return labels.join(agg, "msno", "left").join(members, "msno", "left").fillna(0)
