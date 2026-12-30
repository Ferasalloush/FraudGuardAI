import numpy as np
import pandas as pd


def validate_transaction_amount(amounts: pd.Series) -> None:
    valid = np.isfinite(amounts) & amounts.ge(0)
    if not valid.fillna(False).all():
        raise ValueError(
            "İşlem tutarı (TransactionAmt) sonlu ve negatif olmayan bir sayı olmalıdır."
        )
