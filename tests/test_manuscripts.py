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

RAIZ = Path(__file__).resolve().parent.parent
MANUSCRITOS = [
    RAIZ / 'docs' / 'manuscript.tex',
    RAIZ / 'docs' / 'manuscript_es.tex',
    RAIZ / 'docs' / 'springer' / 'manuscript_qmi.tex',
    RAIZ / 'docs' / 'springer' / 'manuscript_qmi_es.tex',
]

# Remnants left when the backslash of a frequent command is lost. Only those that
# cannot start a word in English or in Spanish are listed.
RESTOS = ['ef{', 'abel{', 'frac{', 'imes', 'oprule', 'idrule',
          'extbf{', 'extit{', 'exttt{', 'egin{', 'nd{']

EXISTENTES = [p for p in MANUSCRITOS if p.exists()]


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_no_broken_macros(ruta):
    """No stray command remnant after a line break or a control character."""
    s = io.open(ruta, encoding='utf-8', newline='').read()
    fallos = []
    for resto in RESTOS:
        for m in re.finditer(re.escape(resto), s):
            anterior = s[m.start() - 1] if m.start() else ' '
            if anterior in '\r\n\t\x0b\x0c':
                ctx = s[max(0, m.start() - 55):m.end() + 15]
                fallos.append(repr(ctx))
    assert not fallos, 'broken macro in %s:\n  %s' % (ruta.name, '\n  '.join(fallos))


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_no_control_characters(ruta):
    """Neither tabs nor other control characters within lines."""
    s = io.open(ruta, encoding='utf-8').read()
    malas = [i for i, l in enumerate(s.split('\n'), 1)
             if '\t' in l or '\x0b' in l or '\x0c' in l]
    assert not malas, 'control characters in %s, lines %s' % (ruta.name, malas)


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_every_table_has_small_and_no_outer_padding(ruta):
    """Tables must fit in their column.

    The width cannot be measured without compiling, but the two measures that make
    it possible can be required: reduced font size and no outer padding. A new
    table that skips this is a candidate to spill over.
    """
    s = io.open(ruta, encoding='utf-8').read()
    fallos = []
    for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}', s, re.S):
        bloque = m.group(0)
        etiqueta = re.search(r'\\label\{([^}]*)\}', bloque)
        nombre = etiqueta.group(1) if etiqueta else '(no label)'
        if '\\small' not in bloque:
            fallos.append('%s without \\small' % nombre)
        for t in re.finditer(r'\\begin\{tabular\}\{([^{}]*)\}', bloque):
            if not t.group(1).startswith('@{}'):
                fallos.append('%s without initial @{}' % nombre)
    assert not fallos, '%s:\n  %s' % (ruta.name, '\n  '.join(fallos))


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_no_unnumbered_standalone_tables(ruta):
    """`center` + `tabular` outside a float is neither numbered nor bounded."""
    s = io.open(ruta, encoding='utf-8').read()
    sueltas = re.findall(r'\\begin\{center\}\s*\\begin\{tabular\}', s)
    assert not sueltas, ('%s: %d table(s) in \\begin{center} without a float; use '
                         '\\begin{table} so that they are numbered and bounded'
                         % (ruta.name, len(sueltas)))
