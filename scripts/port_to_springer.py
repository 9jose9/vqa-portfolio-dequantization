"""Generate the Quantum Machine Intelligence version from the manuscript.

The files in `docs/springer/` are not edited by hand. This script generates
them from `docs/manuscript.tex` and makes exactly these changes:

  - class `sn-jnl`, without the IEEEtran-specific lines;
  - title without a forced line break, authors and affiliation in the Springer
    format (those already in the ported file are kept, since that is where
    they live);
  - `abstract` and `IEEEkeywords` as `\\abstract{}` and `\\keywords{}`;
  - `\\IEEEPARstart{R}{eports}` as running text;
  - the declarations section before the bibliography.

The article has no appendices: what they held is in `docs/supplementary.tex`.

Usage:
    python scripts/port_to_springer.py
"""
from __future__ import annotations

import io
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"

DECLARATIONS = r"""\section*{Declarations}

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

\textbf{Supplementary information.} The supplementary file contains the complete
specification of the audited configuration and of the data (Section~S1), the
design of the effort sweep (Section~S2) and the robustness of the final analysis
to the backtest engine (Section~S3).

"""


def read_text(path: Path) -> str:
    return io.open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")


def between(text: str, start: str, stop: str) -> str:
    i = text.index(start) + len(start)
    return text[i:text.index(stop, i)]


def port(source: Path, destination: Path, declarations: str = DECLARATIONS) -> None:
    src = read_text(source)
    previous = read_text(destination)

    # From the already ported file, the preamble and the author block are kept.
    header = previous[:previous.index("\\title{")]
    authors = previous[previous.index("\\author*"):previous.index("\\abstract{")]
    if "\\usepackage{url}" not in header:
        header = header.replace("\\usepackage{booktabs}\n",
                                    "\\usepackage{booktabs}\n\\usepackage{url}\n")

    title = " ".join(between(src, "\\title{", "}\n").replace("\\\\", " ").split())
    summary = between(src, "\\begin{abstract}\n", "\\end{abstract}").strip()
    keys = between(src, "\\begin{IEEEkeywords}\n", "\\end{IEEEkeywords}").strip()

    body = src[src.index("\\section{"):src.index("\\end{document}")]
    body = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", body)
    assert "IEEE" not in body.replace("\\emph{IEEE Trans", ""), "an IEEEtran macro remains"

    assert "\\appendices" not in body, "the article is expected to have no appendices"
    cut = body.index("\\begin{thebibliography}")
    main_text, bibliography = body[:cut], body[cut:]

    output = (header + "\\title{" + title + "}\n\n" + authors
              + "\\abstract{" + summary + "}\n\n\\keywords{" + keys + "}\n\n"
              + "\\maketitle\n\n" + main_text.rstrip() + "\n\n"
              + declarations
              + bibliography.rstrip() + "\n\n\\end{document}\n")
    io.open(destination, "w", encoding="utf-8", newline="").write(output.replace("\n", "\r\n"))
    print(f"{destination.name}: {len(output.split())} words, title: {title}")


if __name__ == "__main__":
    port(DOCS / "manuscript.tex", DOCS / "springer" / "manuscript_qmi.tex")
