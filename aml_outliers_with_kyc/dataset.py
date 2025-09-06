import polars as pl
from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

from aml_outliers_with_kyc.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

import numpy as np

app = typer.Typer()


# Source of data files: https://www.kaggle.com/datasets/anshankul/ibm-amlsim-example-dataset
@app.command()
def main(
    accounts_path: Path = RAW_DATA_DIR / "accounts.csv",
    transactions_path: Path = RAW_DATA_DIR / "transactions.csv",
    output_trx_post_agg_path: Path = PROCESSED_DATA_DIR / "trx_post_agg.csv",
    output_customers_pre_path: Path = PROCESSED_DATA_DIR / "customers_pre.csv"
):
    logger.info("Processing dataset...")


    # Read the raw data
    accounts = pl.read_csv(accounts_path)
    transactions = pl.read_csv(transactions_path)

    # 1. Expand transactions: each transaction appears twice (sent/received)
    trx_sent = transactions.with_columns(
        TX_TYPE=pl.lit('TRANSFER_SENT')
    ).rename({
        'SENDER_ACCOUNT_ID': 'ACCOUNT_ID',
        'RECEIVER_ACCOUNT_ID': 'COUNTERPARTY_ACCOUNT_ID',
    })
    trx_received = transactions.with_columns(
        TX_TYPE=pl.lit('TRANSFER_RECEIVED')
    ).rename({
        'RECEIVER_ACCOUNT_ID': 'ACCOUNT_ID',
        'SENDER_ACCOUNT_ID': 'COUNTERPARTY_ACCOUNT_ID',
    })
    new_trx = pl.concat([trx_sent, trx_received], how='diagonal')

    # 2. Sample customers so each can have more than one account
    customers_to_replace = accounts.select('CUSTOMER_ID').sample(10000, with_replacement=True, seed=1989)
    accounts2 = accounts.with_columns(CUSTOMER_ID=customers_to_replace['CUSTOMER_ID'])

    # 3. Join new_trx with accounts to get CUSTOMER_ID for each ACCOUNT_ID
    trx_with_customer = new_trx.join(
        accounts2.select(["ACCOUNT_ID", "CUSTOMER_ID"]),
        on="ACCOUNT_ID",
        how="left"
    )

    # 4. Split into two periods
    cutoff = 100
    trx_prev = trx_with_customer.filter(pl.col("TIMESTAMP") < cutoff)
    trx_post = trx_with_customer.filter(pl.col("TIMESTAMP") >= cutoff)

    # 5. Aggregation expressions
    sent_mask = pl.col("TX_TYPE") == "TRANSFER_SENT"
    recv_mask = pl.col("TX_TYPE") == "TRANSFER_RECEIVED"
    exprs = [
        pl.col("ACCOUNT_ID").n_unique().alias("n_accounts"),
        pl.col("TX_AMOUNT").filter(sent_mask).sum().alias("total_sent"),
        pl.col("TX_AMOUNT").filter(recv_mask).sum().alias("total_received"),
        pl.col("TX_AMOUNT").filter(sent_mask).mean().alias("avg_sent"),
        pl.col("TX_AMOUNT").filter(recv_mask).mean().alias("avg_received"),
        pl.col("TX_ID").filter(sent_mask).count().alias("n_trx_sent"),
        pl.col("TX_ID").filter(recv_mask).count().alias("n_trx_received"),
        pl.col("COUNTERPARTY_ACCOUNT_ID").filter(sent_mask).n_unique().alias("n_distinct_accounts_sent"),
        pl.col("COUNTERPARTY_ACCOUNT_ID").filter(recv_mask).n_unique().alias("n_distinct_accounts_received"),
    ]

    # 6. Aggregate for previous and post periods
    trx_prev_agg = trx_prev.group_by('CUSTOMER_ID').agg(exprs)
    trx_post_agg = trx_post.group_by('CUSTOMER_ID').agg(exprs)

    # 7. Add initial balance to previous period
    trx_prev_agg = trx_prev_agg.join(
        accounts.select('CUSTOMER_ID', 'INIT_BALANCE').group_by('CUSTOMER_ID').sum(),
        on="CUSTOMER_ID"
    )

    # 8. Generate fake KYC data
    def generate_kyc(customers: list[str]) -> pl.DataFrame:
        n = len(customers)
        occ_income_dist = {
            "11100 - Financial auditors/accountants": (75000, 18000),
            "21211 - Data scientists": (115000, 25000),
            "60020 - Retail sales supervisors": (55000, 12000),
            "44100 - Home child care providers": (38000, 10000),
            "75110 - Transport truck drivers": (65000, 15000),
            "62200 - Chefs": (48000, 12000),
            "32120 - Medical laboratory technologists": (75000, 15000),
            "72400 - Construction trades helpers": (52000, 12000),
            "63101 - Food service supervisors": (45000, 10000),
            "72020 - Computer network technicians": (80000, 16000),
        }
        occs = list(occ_income_dist.keys())
        occ_idx = np.random.randint(0, len(occs), size=n)
        occupation = np.array([occs[i] for i in occ_idx])
        means, stds = zip(*[occ_income_dist[o] for o in occupation])
        income = np.random.normal(means, stds).astype(int)
        age = np.random.normal(40, 22, size=n).clip(18, 80).astype(int)
        educ_choices = ["High School", "College", "Bachelor's", "Master's"]
        education = np.empty(n, dtype=object)
        for mask, probs in [
            (age < 25, [0.1, 0.35, 0.35, 0.2]),
            ((age >= 25) & (age < 35), [0.2, 0.4, 0.3, 0.1]),
            (age >= 35, [0.3, 0.3, 0.3, 0.1]),
        ]:
            k = mask.sum()
            if k > 0:
                education[mask] = np.random.choice(educ_choices, size=k, p=probs)
        tenure = np.maximum(0.1, np.random.normal(age / 3, 3)).round(1)
        risk_profile = np.empty(n, dtype=object)
        for mask, probs in [
            (income > 100000, [0.5, 0.3, 0.2]),
            (income < 40000, [0.2, 0.5, 0.3]),
            ((income >= 40000) & (income <= 100000), [0.3, 0.4, 0.3]),
        ]:
            k = mask.sum()
            if k > 0:
                risk_profile[mask] = np.random.choice(["Low", "Medium", "High"], size=k, p=probs)
        gender = np.random.choice(["Male", "Female", "Other"], size=n)
        return pl.DataFrame({
            "CUSTOMER_ID": customers,
            "occupation_noc": occupation,
            "age": age,
            "income": income,
            "gender": gender,
            "education": education,
            "account_tenure_years": tenure,
            "risk_profile": risk_profile,
        })

    df_kyc = generate_kyc(list(trx_prev_agg['CUSTOMER_ID']))
    df_customers_pre = trx_prev_agg.join(df_kyc, on='CUSTOMER_ID', how='left')

    # 9. Save outputs
    PROCESSED_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    trx_post_agg.drop('n_accounts').write_csv(output_trx_post_agg_path)
    df_customers_pre.write_csv(output_customers_pre_path)


    logger.success(f"Processing datasets complete. Saved to {PROCESSED_DATA_DIR}.")


if __name__ == "__main__":
    app()
