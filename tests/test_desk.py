import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from engine import desk


def test_clean():
    assert desk.clean("[TICKET ID] - New Support Ticket received  - Printer 12345 broken") == "printer 0 broken"


def test_score_on_unseen_tickets():
    a, b = pd.read_parquet("data/train.parquet"), pd.read_parquet("data/test.parquet")
    b = b[~b.text.isin(set(a.text))]
    r = desk.report()
    assert len(b) == r["test"]
    s = b.sample(160, random_state=0)
    right = (desk.chances(s.text.tolist()).argmax(1) == s.label.to_numpy()).mean()
    assert abs(right - r["exam"]["deep"]["right"]) < .08


def test_shape_and_sum():
    p = desk.chances(["printer is broken", "Outlook error"])
    assert p.shape == (2, 7) and np.allclose(p.sum(1), 1, atol=1e-4)
    assert desk.chances([]).shape == (0, 7)


def test_clear_tickets():
    got = [desk.DESKS[i][0] for i in desk.chances(["The printer on floor 2 does not print", "Outlook shows an error when I open my mailbox", "La impresora no funciona"]).argmax(1)]
    assert got == ["Devices and printers", "Email and Office", "Devices and printers"]


def test_words_that_matter():
    bits = desk.telling("hello please the printer is broken")
    assert max(bits, key=lambda b: b[1])[0] == "printer"


def test_app():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=120).run()
    assert not app.exception
    app.text_area[0].set_value("").run()
    assert not app.exception
    app.text_input[0].set_value("printer").run()
    assert not app.exception
