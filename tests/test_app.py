import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("brand", ["All brands", "American", "JetBlue"])
def test_dashboard_renders(brand):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.selectbox[0].set_value(brand).run()
    assert not app.exception
    assert "% negative" in app.markdown[0].value


def test_american_late_start_is_not_reported_as_a_spike():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    spikes = next(d.value for d in app.dataframe if "Average before" in d.value)
    assert len(spikes) == 7
    assert "American" not in set(spikes.Brand)


def test_empty_tweet_is_rejected():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].set_value("  ")
    app.button[0].click().run()
    assert not app.exception
    assert app.warning[0].value == "Write a tweet first."


def test_platform_tab_compares_the_same_brand_on_both_sites():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.selectbox[0].set_value("Virgin America").run()
    assert not app.exception
    text = next(m.value for m in app.markdown if "On Twitter" in m.value)
    assert "tweets about Virgin America" in text and "**36%**" in text and "**29%**" in text
