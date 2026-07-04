"""Context-window slicing utilities.

Model adapters in this project either handle their own internal windowing
(``neuralforecast``-backed trainable models) or accept an arbitrary-length
context array (zero-shot foundation models), so this module only needs to slice
out the trailing context window a caller wants to hand to a model -- not build
fixed-size sliding-window training tuples.
"""

from __future__ import annotations

import pandas as pd


def take_context(
    data: pd.Series | pd.DataFrame, as_of: pd.Timestamp, context_length: int
) -> pd.Series | pd.DataFrame:
    """Return the trailing ``context_length`` rows up to and including ``as_of``.

    Args:
        data: Series or DataFrame indexed by timestamp.
        as_of: Last timestamp to include.
        context_length: Number of trailing rows to keep.

    Returns:
        The trailing ``context_length`` rows of ``data.loc[:as_of]``.
    """
    return data.loc[:as_of].iloc[-context_length:]
