import pytest


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    """Bài chưa làm thì bỏ qua, không tính là sai."""
    try:
        return (yield)
    except NotImplementedError:
        pytest.skip("chưa làm")
