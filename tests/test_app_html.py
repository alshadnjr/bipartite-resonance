from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _assert_no_codeblock_html(at):
    for block in at.markdown:
        value = block.value
        if "<div" not in value:
            continue
        first_line = value.splitlines()[0]
        assert not first_line.startswith("    "), (
            f"HTML markdown block starts with 4+ spaces and will render as a code block: {first_line!r}"
        )
        assert "\n\n" not in value.strip(), (
            f"HTML markdown block contains a blank line, which terminates the HTML block in Markdown: {value!r}"
        )


def test_home_page_html_blocks_are_not_indented_code_blocks():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    _assert_no_codeblock_html(at)


def test_discover_page_html_blocks_are_not_indented_code_blocks():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    at.sidebar.radio[0].set_value("Discover").run(timeout=15)
    assert not at.exception
    _assert_no_codeblock_html(at)
