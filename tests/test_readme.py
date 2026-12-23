"""What the README shows and names, against what the code prints and holds."""

import re
import subprocess
import sys

import pytest

from tests.conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
PNG = b"\x89PNG\r\n\x1a\n"


def blocks(language: str) -> list[str]:
    """The fenced blocks of the README written in `language` ("" for none)."""
    found, current, inside = [], [], None
    for line in README.splitlines():
        if line.startswith("```"):
            if inside is None:
                inside, current = line[3:].strip(), []
            else:
                if inside == language:
                    found.append("\n".join(current))
                inside = None
        elif inside is not None:
            current.append(line)
    return found


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def same_figures(shown: str, printed: str) -> bool:
    """Same words, and every number within a unit and a half of the last
    digit shown: the optimizer's fourth decimal can move with SciPy's version."""
    if NUMBER.sub("#", shown).split() != NUMBER.sub("#", printed).split():
        return False
    for a, b in zip(NUMBER.findall(shown), NUMBER.findall(printed)):
        decimals = len(a.partition(".")[2])
        if abs(float(a) - float(b)) > 1.5 * 10**-decimals:
            return False
    return True


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    """The offline example, run as the README says but from an empty folder,
    so that the picture it writes does not land in the checkout."""
    folder = tmp_path_factory.mktemp("example")
    done = subprocess.run([sys.executable, str(ROOT / "examples" / "example_portfolio.py")],
                          cwd=folder, capture_output=True, text=True, check=True)
    return folder, done.stdout


def test_the_example_prints_what_the_readme_shows(example):
    _, output = example
    shown = [block for block in blocks("") if "Max Sharpe portfolio" in block]
    assert len(shown) == 1, "the README should show the example's output once"
    shown_lines = shown[0].strip("\n").splitlines()
    printed_lines = output.strip("\n").splitlines()
    assert len(shown_lines) == len(printed_lines)
    for shown_line, printed_line in zip(shown_lines, printed_lines):
        assert same_figures(shown_line, printed_line), f"README: {shown_line!r}, example: {printed_line!r}"


def test_same_figures_tells_lines_apart():
    assert same_figures("  Sharpe:   1.47", "  Sharpe:              1.47")
    assert same_figures("TECH_A  0.3131  0.0168", "TECH_A  0.3130  0.0169")
    assert not same_figures("TECH_A  0.3131", "TECH_A  0.3141")
    assert not same_figures("  Ann. return:  23.01%", "  Ann. return:  23.10%")
    assert not same_figures("  Ann. return:  23.01%", "  Ann. volatility:  23.01%")


def test_the_example_writes_the_frontier_picture(example):
    folder, output = example
    picture = folder / "efficient_frontier.png"
    assert picture.read_bytes().startswith(PNG)
    assert "Efficient frontier saved to efficient_frontier.png" in output


def test_the_usage_snippet_runs(fake_yfinance, tmp_path, monkeypatch, capsys):
    # The snippet asks Yahoo Finance for five tickers; here yfinance is a
    # stand-in that answers from the sample prices.
    snippet = [block for block in blocks("python") if "fetch_prices" in block]
    assert len(snippet) == 1
    monkeypatch.chdir(tmp_path)
    exec(compile(snippet[0], "README.md", "exec"), {})
    assert fake_yfinance.calls[0]["tickers"] == ["AAPL", "MSFT", "JPM", "XOM", "KO"]
    assert (tmp_path / "frontier.png").read_bytes().startswith(PNG)
    printed = capsys.readouterr().out
    assert "Ann. volatility" in printed and "AAPL" in printed


def test_the_shell_commands_name_files_that_exist():
    commands = "\n".join(blocks("bash"))
    assert "python examples/example_portfolio.py" in commands
    assert "pip install -r requirements.txt" in commands
    for path in re.findall(r"[\w./-]+\.(?:py|txt)", commands):
        assert (ROOT / path).is_file(), path


def test_the_pictures_and_files_the_readme_names_exist():
    pictures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README)
    assert pictures == ["docs/efficient_frontier.png"]
    for picture in pictures:
        assert (ROOT / picture).read_bytes().startswith(PNG), picture
    tree = [block for block in blocks("") if "├──" in block]
    assert len(tree) == 1
    names = re.findall(r"[\w/]+\.(?:py|csv|png)", tree[0])
    assert len(names) == 8
    for name in names:
        assert list(ROOT.rglob(name)), name


def test_the_figures_quoted_in_the_text(sample_returns):
    # The paragraph "Two annual returns" quotes both conventions.
    from portfolio import (annualized_inputs, annualized_return, max_sharpe_weights,
                           portfolio_performance, portfolio_returns, sharpe_ratio)
    section = README.split("### Two annual returns")[1].split("## Project structure")[0]

    tech = sample_returns["TECH_A"]
    assert f"{annualized_return(tech):.2%} a year by the first" in section
    assert f"{tech.mean() * 252:.2%} by the second" in section

    weights = max_sharpe_weights(sample_returns, risk_free=0.02)
    arithmetic, vol = portfolio_performance(weights, *annualized_inputs(sample_returns))
    series = portfolio_returns(sample_returns, weights)
    assert f"{arithmetic:.2%} by the second" in section
    assert f"{annualized_return(series):.2%} compounded" in section
    assert f"{(arithmetic - 0.02) / vol:.2f} or {sharpe_ratio(series, 0.02):.2f}" in section


def test_the_readme_ends_with_the_note_on_ai_assistance():
    assert README.rstrip("\n").endswith("Built with AI assistance.")
