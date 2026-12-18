import pytest

from task_agent.sandbox import SandboxError, safe_path


def test_relative_and_absolute_paths_resolve_inside(data_dir):
    assert safe_path("dates.txt") == data_dir / "dates.txt"
    assert safe_path(str(data_dir / "dates.txt")) == data_dir / "dates.txt"


@pytest.mark.parametrize("bad", ["/etc/passwd", "../secret.txt", "logs/../../x", "/"])
def test_paths_outside_data_dir_are_blocked(data_dir, bad):
    with pytest.raises(SandboxError):
        safe_path(bad)


def test_symlink_escape_is_blocked(data_dir, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (data_dir / "link.txt").symlink_to(outside)
    with pytest.raises(SandboxError):
        safe_path("link.txt")
