"""Prueba de humo: la app arranca con los datos y el modelo del repo y predice."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_la_app_arranca_y_predice():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3
    prediccion = next(m for m in at.metric if m.label == "Producción estimada")
    assert float(prediccion.value.split()[0]) > 0
