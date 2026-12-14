"""Checks on the manuscripts that LaTeX does not do by itself.

The two failures that motivate this file share an unpleasant property: they
compile without error and are only visible by looking at the rendered PDF.

1. Broken macros. If an edit loses the backslash of `\\ref` or `\\rho`, the
   next character is read as an escape --`\\r` is a carriage return-- and the
   .tex is left with a stray `ef{...}` or `ho`. LaTeX typesets it as text and
   carries on.

2. Tables wider than their column. In a two-column layout they spill over the
   neighbouring column; LaTeX only leaves an Overfull \\hbox in the log.
"""
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Every manuscript source present, including translations kept locally.
MANUSCRIPTS = sorted((ROOT / 'docs').glob('manuscript*.tex')) + sorted(
    (ROOT / 'docs' / 'springer').glob('manuscript_qmi*.tex'))

# Remnants left when the backslash of a frequent command is lost. Only those that
# cannot start a word in English or in Spanish are listed.
REMNANTS = ['ef{', 'abel{', 'frac{', 'imes', 'oprule', 'idrule',
          'extbf{', 'extit{', 'exttt{', 'egin{', 'nd{']

EXISTING = MANUSCRIPTS


@pytest.mark.parametrize('path', EXISTING, ids=lambda p: p.name)
def test_no_broken_macros(path):
    """No stray command remnant after a line break or a control character."""
    s = io.open(path, encoding='utf-8', newline='').read()
    failures = []
    for rest in REMNANTS:
        for m in re.finditer(re.escape(rest), s):
            previous = s[m.start() - 1] if m.start() else ' '
            if previous in '\r\n\t\x0b\x0c':
                ctx = s[max(0, m.start() - 55):m.end() + 15]
                failures.append(repr(ctx))
    assert not failures, 'broken macro in %s:\n  %s' % (path.name, '\n  '.join(failures))


@pytest.mark.parametrize('path', EXISTING, ids=lambda p: p.name)
def test_no_control_characters(path):
    """Neither tabs nor other control characters within lines."""
    s = io.open(path, encoding='utf-8').read()
    bad = [i for i, l in enumerate(s.split('\n'), 1)
             if '\t' in l or '\x0b' in l or '\x0c' in l]
    assert not bad, 'control characters in %s, lines %s' % (path.name, bad)


@pytest.mark.parametrize('path', EXISTING, ids=lambda p: p.name)
def test_every_table_has_small_and_no_outer_padding(path):
    """Tables must fit in their column.

    The width cannot be measured without compiling, but the two measures that make
    it possible can be required: reduced font size and no outer padding. A new
    table that skips this is a candidate to spill over.
    """
    s = io.open(path, encoding='utf-8').read()
    failures = []
    for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}', s, re.S):
        block = m.group(0)
        label = re.search(r'\\label\{([^}]*)\}', block)
        name = label.group(1) if label else '(no label)'
        if '\\small' not in block:
            failures.append('%s without \\small' % name)
        for t in re.finditer(r'\\begin\{tabular\}\{([^{}]*)\}', block):
            if not t.group(1).startswith('@{}'):
                failures.append('%s without initial @{}' % name)
    assert not failures, '%s:\n  %s' % (path.name, '\n  '.join(failures))


@pytest.mark.parametrize('path', EXISTING, ids=lambda p: p.name)
def test_no_unnumbered_standalone_tables(path):
    """`center` + `tabular` outside a float is neither numbered nor bounded."""
    s = io.open(path, encoding='utf-8').read()
    loose = re.findall(r'\\begin\{center\}\s*\\begin\{tabular\}', s)
    assert not loose, ('%s: %d table(s) in \\begin{center} without a float; use '
                         '\\begin{table} so that they are numbered and bounded'
                         % (path.name, len(loose)))
