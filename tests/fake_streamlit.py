"""
A tiny stand-in for the streamlit module so app.py can be run in tests
without a browser. It records what the page writes and returns each
widget's current value (from session_state, or its default).
"""
import contextlib
import types
from unittest.mock import MagicMock


class FakeStreamlit(types.ModuleType):
    def __init__(self, submit=False):
        super().__init__("streamlit")
        self.session_state = {}
        self.markdown_calls = []
        self.figures = []
        self.tables = []
        self.downloads = []
        self.submit = submit
        self.sidebar = self._cm()

    # -- helpers
    @staticmethod
    def _cm():
        m = MagicMock()
        m.__enter__ = lambda s: s
        m.__exit__ = lambda s, *a: False
        return m

    def _value(self, key, default):
        if key is not None:
            return self.session_state.setdefault(key, default)
        return default

    # -- page
    def set_page_config(self, **kw): pass
    def markdown(self, body, unsafe_allow_html=False): self.markdown_calls.append(body)
    def caption(self, body): pass
    def stop(self): raise RuntimeError("st.stop called")
    def rerun(self): raise RuntimeError("st.rerun called")

    def cache_data(self, *args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    def cache_resource(self, *args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    def spinner(self, *a, **k): return self._cm()
    def expander(self, *a, **k): return self._cm()
    def form(self, *a, **k): return self._cm()
    def columns(self, n, **k):
        n = n if isinstance(n, int) else len(n)
        return [FakeStreamlitColumn(self) for _ in range(n)]
    def tabs(self, labels): return [self._cm() for _ in labels]

    # -- output
    def pyplot(self, fig, **kw): self.figures.append(fig)
    def dataframe(self, df, **kw): self.tables.append(df)
    def download_button(self, label, data, *a, **k): self.downloads.append((label, data))
    def form_submit_button(self, label): return self.submit
    def file_uploader(self, *a, **k): return None
    def button(self, label, on_click=None, args=(), key=None, **k): return False

    # -- inputs
    def selectbox(self, label, options, index=0, key=None, **k):
        return self._value(key, list(options)[index])

    def number_input(self, label, *args, key=None, value=None, min_value=None, **k):
        if value is None:
            value = args[0] if args and min_value is None else (min_value if min_value is not None else 0)
        return self._value(key, value)

    def slider(self, label, *args, key=None, value=None, **k):
        if value is None:
            value = args[2] if len(args) > 2 else args[0]
        return self._value(key, value)

    def select_slider(self, label, options=(), value=None, key=None, **k):
        return self._value(key, value if value is not None else list(options)[0])

    def radio(self, label, options, index=0, key=None, **k):
        return self._value(key, list(options)[index])

    def text_input(self, label, value="", key=None, **k):
        return self._value(key, value)

    def checkbox(self, label, value=False, key=None, **k): return self._value(key, value)


class FakeStreamlitColumn:
    """A column: context manager that forwards calls to the main fake."""
    def __init__(self, parent):
        self._parent = parent

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._parent, name)
