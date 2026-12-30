import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from config import BASE_DIR, FEATURES, PROCESSED_DIR


def test_batch_rejects_invalid_amounts():
    page = AppTest.from_file(str(BASE_DIR / "app.py")).switch_page("pages/4_Toplu_Analiz.py").run()
    sample = pd.read_csv(PROCESSED_DIR / "test_data.csv", nrows=1)[FEATURES]

    for amount in (sample["TransactionAmt"].iloc[0], 0, -1, np.nan, np.inf):
        transactions = sample.assign(TransactionAmt=amount)
        page.get("file_uploader")[0].upload(
            "transactions.csv", transactions.to_csv(index=False).encode("utf-8"), "text/csv"
        ).run()
        page.button[-1].click().run()

        assert not page.exception
        if np.isfinite(amount) and amount >= 0:
            assert not page.error
            assert len(page.session_state["batch_results"]) == 1
        else:
            assert "TransactionAmt" in page.error[0].value
            assert "batch_results" not in page.session_state


def test_sample_label_clears_only_after_editing_the_sample():
    page = AppTest.from_file(str(BASE_DIR / "app.py")).switch_page("pages/3_Islem_Analizi.py").run()
    page.button[1].click().run()
    page.button[-1].click().run()

    assert not page.exception
    assert not page.error
    assert page.session_state["sample_label"] == 1

    version = page.session_state["transaction_version"]
    amount = page.text_input(key=f"TransactionAmt_{version}")
    changed_amount = float(amount.value) + 100
    amount.set_value(str(changed_amount))
    page.button[-1].click().run()

    assert not page.exception
    assert not page.error
    assert page.session_state["transaction_result"]["data"]["TransactionAmt"] == changed_amount
    assert page.session_state["sample_label"] is None
    assert not any("Yüklenen örneğin gerçek sınıfı" in caption.value for caption in page.caption)
