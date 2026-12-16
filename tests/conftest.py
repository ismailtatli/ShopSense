from __future__ import annotations

import socket

import pandas as pd
import pytest

from shopsense.schema import COLUMNS


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Tests must not access the network")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setenv("MPLCONFIGDIR", ".mplconfig")


@pytest.fixture
def raw():
    row = [
        "0",
        "0.0",
        "0",
        "0.0",
        "1",
        "12.5",
        "0",
        "0.2",
        "0",
        "0",
        "Feb",
        "1",
        "1",
        "1",
        "1",
        "Returning_Visitor",
        "FALSE",
        "FALSE",
    ]
    rows = [row.copy() for _ in range(5)]
    rows[1][0] = "1"
    rows[2][0] = "2"
    rows[3][0] = "3"
    rows[4][0] = "100"
    rows[4][-1] = "TRUE"
    return pd.DataFrame(rows, columns=COLUMNS, dtype="string")


@pytest.fixture
def sessions():
    import numpy as np

    from shopsense.schema import MONTHS, VISITORS, validate

    i = np.arange(1000)
    frame = pd.DataFrame(
        {
            "Administrative": i % 20,
            "Administrative_Duration": i / 10,
            "Informational": i % 5,
            "Informational_Duration": (i % 100) / 4,
            "ProductRelated": i + 1,
            "ProductRelated_Duration": i * 0.8,
            "BounceRates": (i % 10) * 0.01,
            "ExitRates": (i % 20) * 0.01,
            "PageValues": (i % 7) * 1.5,
            "SpecialDay": (i % 6) / 5,
            "Month": [MONTHS[v % 12] for v in i],
            "OperatingSystems": i % 8 + 1,
            "Browser": i % 13 + 1,
            "Region": i % 9 + 1,
            "TrafficType": i % 20 + 1,
            "VisitorType": [VISITORS[v % 3] for v in i],
            "Weekend": i % 2,
            "Revenue": ["TRUE" if v % 5 == 0 else "FALSE" for v in i],
        },
        columns=COLUMNS,
    ).astype("string")
    for start in range(1, 100, 5):
        frame.loc[start + 1] = frame.loc[start]
    return validate(frame, full=False)


@pytest.fixture
def frozen(tmp_path, sessions, monkeypatch):
    from shopsense import split

    digest = "a" * 64
    monkeypatch.setattr(
        split, "_source", lambda raw_dir, expected: (sessions.copy(deep=True), {"sha256": digest})
    )
    settings = {**split.POLICY, "source_sha256": digest}
    directory = tmp_path / "split"
    split.freeze(tmp_path / "raw", directory, settings)
    return split.training(tmp_path / "raw", directory, settings), directory, settings
