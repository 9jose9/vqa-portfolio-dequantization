"""Generate the Quantum Machine Intelligence version from the manuscript.

The files in `docs/springer/` are not edited by hand. This script generates
them from `docs/manuscript.tex` and `docs/manuscript_es.tex` and makes exactly
these changes:

  - class `sn-jnl`, without the IEEEtran-specific lines;
  - title without a forced line break, authors and affiliation in the Springer
    format (those already in the ported file are kept, since that is where
    they live);
  - `abstract` and `IEEEkeywords` as `\\abstract{}` and `\\keywords{}`;
  - `\\IEEEPARstart{R}{eports}` as running text;
  - `\\appendices` as an `appendices` environment;
  - the declarations section before the appendices and the bibliography.

Usage:
    python scripts/port_to_springer.py
"""
from __future__ import annotations

import io
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"

DECLARACIONES = {
    "en": r"""\section*{Declarations}

\textbf{Funding.} The authors declare that no funds, grants or other support
were received during the preparation of this manuscript.

\textbf{Competing interests.} The authors declare no competing interests.

\textbf{Data availability.} All price series derive from a single snapshot of
a public vendor (Yahoo Finance). The vendor's terms do not clearly permit
redistribution, so the repository below provides the retrieval code, the exact
universes and date ranges, and the SHA-256 digests of the snapshot, which is
available from the corresponding author on request. The derived datasets
backing every table and figure are in the \texttt{results/} directory of the
repository.

\textbf{Code availability.} Code, derived data, the analysis protocol and the
specifications written before each experiment are at
\url{https://github.com/9jose9/vqa-portfolio-dequantization}. Every table and
figure regenerates from the analysis code.

""",
    "es": r"""\section*{Declaraciones}

\textbf{Financiación.} Los autores declaran que no han recibido fondos,
subvenciones ni otro apoyo durante la preparación de este manuscrito.

\textbf{Conflicto de intereses.} Los autores declaran no tener conflictos de
intereses.

\textbf{Disponibilidad de los datos.} Todas las series de precios proceden de
una única extracción de un proveedor público (Yahoo Finance). Las condiciones
del proveedor no permiten con claridad su redistribución, de modo que el
repositorio indicado abajo aporta el código de descarga, los universos y rangos
de fechas exactos y los resúmenes SHA-256 de la extracción, que está disponible
previa petición al autor de correspondencia. Los conjuntos de datos derivados
que respaldan cada tabla y figura están en el directorio \texttt{results/} del
repositorio.

\textbf{Disponibilidad del código.} El código, los datos derivados, el protocolo de
análisis y las especificaciones escritas antes de cada experimento están en
\url{https://github.com/9jose9/vqa-portfolio-dequantization}. Todas las tablas y
figuras se regeneran a partir del código de análisis.

""",
}


def lee(ruta: Path) -> str:
    return io.open(ruta, encoding="utf-8", newline="").read().replace("\r\n", "\n")


def entre(texto: str, ini: str, fin: str) -> str:
    i = texto.index(ini) + len(ini)
    return texto[i:texto.index(fin, i)]


def porta(origen: Path, destino: Path, idioma: str) -> None:
    src = lee(origen)
    previo = lee(destino)

    # From the already ported file, the preamble and the author block are kept.
    cabecera = previo[:previo.index("\\title{")]
    autores = previo[previo.index("\\author*"):previo.index("\\abstract{")]
    if "\\usepackage{url}" not in cabecera:
        cabecera = cabecera.replace("\\usepackage{booktabs}\n",
                                    "\\usepackage{booktabs}\n\\usepackage{url}\n")

    titulo = " ".join(entre(src, "\\title{", "}\n").replace("\\\\", " ").split())
    resumen = entre(src, "\\begin{abstract}\n", "\\end{abstract}").strip()
    claves = entre(src, "\\begin{IEEEkeywords}\n", "\\end{IEEEkeywords}").strip()

    cuerpo = src[src.index("\\section{"):src.index("\\end{document}")]
    cuerpo = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", cuerpo)
    assert "IEEE" not in cuerpo.replace("\\emph{IEEE Trans", ""), "an IEEEtran macro remains"

    principal, resto = cuerpo.split("\\appendices\n")
    apendices, biblio = resto[:resto.index("\\begin{thebibliography}")], \
        resto[resto.index("\\begin{thebibliography}"):]

    salida = (cabecera + "\\title{" + titulo + "}\n\n" + autores
              + "\\abstract{" + resumen + "}\n\n\\keywords{" + claves + "}\n\n"
              + "\\maketitle\n\n" + principal.rstrip() + "\n\n"
              + DECLARACIONES[idioma]
              + "\\begin{appendices}\n" + apendices.rstrip() + "\n\n\\end{appendices}\n\n"
              + biblio.rstrip() + "\n\n\\end{document}\n")
    io.open(destino, "w", encoding="utf-8", newline="").write(salida.replace("\n", "\r\n"))
    print(f"{destino.name}: {len(salida.split())} words, title: {titulo}")


if __name__ == "__main__":
    porta(DOCS / "manuscript.tex", DOCS / "springer" / "manuscript_qmi.tex", "en")
    porta(DOCS / "manuscript_es.tex", DOCS / "springer" / "manuscript_qmi_es.tex", "es")
