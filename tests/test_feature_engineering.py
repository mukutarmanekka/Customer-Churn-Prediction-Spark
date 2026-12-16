import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.sql import SparkSession

from src.feature_contract import FEATURES
from src.feature_engineering import build_cohort_features


@pytest.fixture(scope="module")
def spark():
    session = (SparkSession.builder.master("local[2]")
               .appName("feature-engineering-tests")
               .config("spark.ui.enabled", "false")
               .getOrCreate())
    yield session
    session.stop()


def test_cohort_features_respect_the_requested_cutoff(spark, tmp_path):
    labels_path = tmp_path / "labels.csv"
    transactions_path = tmp_path / "transactions.csv"
    members_path = tmp_path / "members.csv"

    labels_path.write_text(
        "msno,is_churn\nsubscriber-1,0\nsubscriber-2,1\n", encoding="utf-8"
    )
    transactions_path.write_text(
        "msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,"
        "is_auto_renew,is_cancel,transaction_date,membership_expire_date\n"
        "subscriber-1,1,30,100,100,1,0,20270101,20270131\n"
        "subscriber-1,1,30,100,100,1,0,20270201,20270301\n"
        "subscriber-2,2,30,100,100,0,0,20270115,20270214\n",
        encoding="utf-8"
    )
    members_path.write_text(
        "msno,city,bd,gender,registered_via,registration_init_time\n"
        "subscriber-1,1,25,male,7,20200101\n"
        "subscriber-2,2,30,female,7,20200101\n",
        encoding="utf-8"
    )

    result = build_cohort_features(
        spark, str(labels_path), str(transactions_path), str(members_path), "2027-01-31"
    ).orderBy("msno").collect()

    assert all(feature in result[0].asDict() for feature in FEATURES)
    assert result[0]["transaction_count"] == 1
    assert result[0]["days_since_last_transaction"] == 30
    assert result[1]["transaction_count"] == 1
    assert result[1]["days_since_last_transaction"] == 16
