"""Check the installed distribution and its public entry point."""

from importlib.metadata import distribution

import litkit


def test_distribution() -> None:
    package = distribution("chatty-litkit")
    assert package.version == litkit.__version__
    scripts = package.entry_points.select(group="console_scripts")
    assert scripts["litkit"].value == "litkit.cli:main"
    assert all("@" not in dep for dep in package.requires or [])
