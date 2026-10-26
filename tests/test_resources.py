from ibn.resources import ResourceVector


def test_add():
    """Adding sums each dimension component-wise."""
    a = ResourceVector(1.0, 1, 1.0, 1.0)
    b = ResourceVector(2.0, 2, 2.0, 2.0)
    assert a + b == ResourceVector(3.0, 3, 3.0, 3.0)


def test_sub():
    """Subtracting yields the per-dimension difference."""
    result = ResourceVector(5.0, 5, 5.0, 5.0) - ResourceVector(2.0, 2, 2.0, 2.0)
    assert result == ResourceVector(3.0, 3, 3.0, 3.0)


def test_sub_allows_negative():
    """Subtraction is not clamped; negative components are allowed."""
    result = ResourceVector(1.0, 1, 1.0, 1.0) - ResourceVector(2.0, 2, 2.0, 2.0)
    assert result == ResourceVector(-1.0, -1, -1.0, -1.0)


def test_zero_defaults():
    """An empty vector defaults to zero on every dimension."""
    assert ResourceVector() == ResourceVector(0.0, 0, 0.0, 0.0)
