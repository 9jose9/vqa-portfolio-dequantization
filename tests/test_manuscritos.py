"""Comprobaciones sobre los manuscritos que LaTeX no hace por si mismo.

Los dos fallos que motivan este fichero comparten una propiedad desagradable:
compilan sin error y solo se ven mirando el PDF renderizado.

1. Macros partidas. Si una edicion pierde la barra de `\\ref` o `\\rho`, el
   caracter siguiente se interpreta como escape --`\\r` es retorno de carro-- y
   en el .tex queda `ef{...}` o `ho` suelto. LaTeX lo compone como texto y sigue
   adelante.

2. Tablas mas anchas que su columna. En una maqueta a dos columnas se derraman
   sobre la columna vecina; LaTeX solo deja un Overfull \\hbox en el log.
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

# Restos que quedan al perder la barra de un comando frecuente. Se listan solo
# los que no pueden empezar una palabra en ingles ni en castellano.
RESTOS = ['ef{', 'abel{', 'frac{', 'imes', 'oprule', 'idrule',
          'extbf{', 'extit{', 'exttt{', 'egin{', 'nd{']

EXISTENTES = [p for p in MANUSCRITOS if p.exists()]


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_sin_macros_partidas(ruta):
    """Ningun resto de comando suelto tras un salto o un caracter de control."""
    s = io.open(ruta, encoding='utf-8', newline='').read()
    fallos = []
    for resto in RESTOS:
        for m in re.finditer(re.escape(resto), s):
            anterior = s[m.start() - 1] if m.start() else ' '
            if anterior in '\r\n\t\x0b\x0c':
                ctx = s[max(0, m.start() - 55):m.end() + 15]
                fallos.append(repr(ctx))
    assert not fallos, 'macro partida en %s:\n  %s' % (ruta.name, '\n  '.join(fallos))


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_sin_caracteres_de_control(ruta):
    """Ni tabuladores ni retornos sueltos dentro de las lineas."""
    s = io.open(ruta, encoding='utf-8').read()
    malas = [i for i, l in enumerate(s.split('\n'), 1)
             if '\t' in l or '\x0b' in l or '\x0c' in l]
    assert not malas, 'caracteres de control en %s, lineas %s' % (ruta.name, malas)


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_toda_tabla_lleva_small_y_sin_relleno_exterior(ruta):
    """Las tablas deben caber en su columna.

    No se puede medir el ancho sin compilar, pero si exigir las dos medidas que
    lo hacen posible: cuerpo reducido y sin relleno exterior. Una tabla nueva
    que se salte esto es la candidata a derramarse.
    """
    s = io.open(ruta, encoding='utf-8').read()
    fallos = []
    for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}', s, re.S):
        bloque = m.group(0)
        etiqueta = re.search(r'\\label\{([^}]*)\}', bloque)
        nombre = etiqueta.group(1) if etiqueta else '(sin label)'
        if '\\small' not in bloque:
            fallos.append('%s sin \\small' % nombre)
        for t in re.finditer(r'\\begin\{tabular\}\{([^{}]*)\}', bloque):
            if not t.group(1).startswith('@{}'):
                fallos.append('%s sin @{} inicial' % nombre)
    assert not fallos, '%s:\n  %s' % (ruta.name, '\n  '.join(fallos))


@pytest.mark.parametrize('ruta', EXISTENTES, ids=lambda p: p.name)
def test_ninguna_tabla_suelta_sin_numerar(ruta):
    """`center` + `tabular` fuera de un float no se numera ni se acota."""
    s = io.open(ruta, encoding='utf-8').read()
    sueltas = re.findall(r'\\begin\{center\}\s*\\begin\{tabular\}', s)
    assert not sueltas, ('%s: %d tabla(s) en \\begin{center} sin float; usar '
                         '\\begin{table} para que se numeren y se acoten'
                         % (ruta.name, len(sueltas)))
