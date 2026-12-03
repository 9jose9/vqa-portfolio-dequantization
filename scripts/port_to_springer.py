"""Genera la version de Quantum Machine Intelligence a partir del manuscrito.

`docs/PORT_TO_SPRINGER.md` describe el porte y dice que los ficheros de
`docs/springer/` no se editan a mano. El guion que los generaba no estaba en el
repositorio; este lo sustituye y hace exactamente los cambios que aquel
documento enumera:

  - clase `sn-jnl`, sin las lineas propias de IEEEtran;
  - titulo sin salto forzado, autores y afiliacion en el formato de Springer
    (se conservan los que ya tiene el fichero portado, que es donde viven);
  - `abstract` y `IEEEkeywords` como `\\abstract{}` y `\\keywords{}`;
  - `\\IEEEPARstart{R}{eports}` como texto corrido;
  - `\\appendices` como entorno `appendices`;
  - la seccion de declaraciones antes de los apendices y la bibliografia.

Uso:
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

\textbf{Data availability.} All price series derive from a single public vendor
snapshot. The exact universes, date ranges and transformations are reproduced by
the code below, and the derived datasets backing every table and figure are in
the \texttt{results/} directory of the repository.

\textbf{Code availability.} Code, data, the analysis protocol and the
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
una única extracción de un proveedor público. Los universos, los rangos de
fechas y las transformaciones exactas los reproduce el código indicado abajo, y
los conjuntos de datos derivados que respaldan cada tabla y figura están en el
directorio \texttt{results/} del repositorio.

\textbf{Disponibilidad del código.} El código, los datos, el protocolo de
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

    # Del fichero ya portado se conservan el preambulo y el bloque de autores.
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
    assert "IEEE" not in cuerpo.replace("\\emph{IEEE Trans", ""), "queda una macro de IEEEtran"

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
    print(f"{destino.name}: {len(salida.split())} palabras, titulo: {titulo}")


if __name__ == "__main__":
    porta(DOCS / "manuscript.tex", DOCS / "springer" / "manuscript_qmi.tex", "en")
    porta(DOCS / "manuscript_es.tex", DOCS / "springer" / "manuscript_qmi_es.tex", "es")
