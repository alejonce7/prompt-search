"""Convierte ``report/informe.md`` a PDF (Markdown -> HTML -> PDF con un navegador).

Por qué así
-----------
El informe mezcla Markdown, tablas, imágenes y fórmulas LaTeX (``$...$`` y
``$$...$$``). Sin una instalación de LaTeX en el sistema, la vía fiable en Windows
es: convertir el Markdown a HTML, renderizar las fórmulas con MathJax y dejar que
un navegador basado en Chromium (Edge o Chrome) imprima el HTML a PDF en modo
headless. Las imágenes se incrustan en base64 para que el PDF sea autocontenido.

Uso (desde la raíz del repo, con el entorno activado):

    python -m experiments.informe_a_pdf
    python -m experiments.informe_a_pdf --in report/informe.md --out report/informe.pdf

Requisitos: la librería ``markdown`` (en requirements) y un navegador Chromium
(Microsoft Edge viene con Windows). El script lo detecta solo.
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
import tempfile
import time
from pathlib import Path

import markdown as md

# Navegadores Chromium candidatos (Windows). El primero que exista se usa.
_CHROMIUM_CANDIDATOS = (
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)

_CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; line-height: 1.45;
       color: #1a1a1a; max-width: 820px; margin: 0 auto; padding: 24px; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #ccc; padding-bottom: 3px; }
h3 { font-size: 12.5pt; margin-top: 1.1em; }
table { border-collapse: collapse; margin: 12px 0; font-size: 10pt; }
th, td { border: 1px solid #bbb; padding: 4px 9px; text-align: left; }
th { background: #f0f0f0; }
img { max-width: 100%; height: auto; display: block; margin: 10px auto; }
code { background: #f4f4f4; padding: 1px 4px; border-radius: 3px; font-size: 9.5pt; }
pre { background: #f4f4f4; padding: 10px; border-radius: 5px; overflow-x: auto; }
blockquote { border-left: 4px solid #ccc; margin-left: 0; padding-left: 14px; color: #555; }
h2 { page-break-after: avoid; }
table, pre, img { page-break-inside: avoid; }
"""

_MATHJAX = """
<script>
MathJax = { tex: { inlineMath: [['$', '$']], displayMath: [['$$', '$$']] },
            options: { skipHtmlTags: ['script','noscript','style','textarea','pre','code'] } };
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
"""


def _quitar_andamiaje(texto: str) -> str:
    """Quita los comentarios y la nota de proceso que no deben salir en el PDF."""
    texto = texto.replace("<!-- SECCION8:INICIO -->", "").replace("<!-- SECCION8:FIN -->", "")
    # Elimina el blockquote de instrucciones "Cómo completar esta sección".
    texto = re.sub(
        r"> \*\*Cómo completar esta sección\.\*\*.*?(?=\n\n)",
        "",
        texto,
        flags=re.DOTALL,
    )
    return texto


def _incrustar_imagenes(html: str, base_dir: Path) -> str:
    """Reemplaza ``src="figuras/x.png"`` por data URIs base64 (PDF autocontenido)."""
    def repl(m: re.Match) -> str:
        ruta = (base_dir / m.group(1)).resolve()
        if not ruta.exists():
            return m.group(0)
        datos = base64.b64encode(ruta.read_bytes()).decode("ascii")
        ext = ruta.suffix.lstrip(".").lower() or "png"
        return f'src="data:image/{ext};base64,{datos}"'

    return re.sub(r'src="([^"]+\.(?:png|jpg|jpeg|gif))"', repl, html)


def construir_html(md_path: Path) -> str:
    """Markdown del informe -> documento HTML completo listo para imprimir."""
    texto = _quitar_andamiaje(md_path.read_text(encoding="utf-8"))
    cuerpo = md.markdown(
        texto,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
    )
    cuerpo = _incrustar_imagenes(cuerpo, md_path.parent)
    return (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
        f"<style>{_CSS}</style>{_MATHJAX}</head><body>{cuerpo}</body></html>"
    )


def _buscar_navegador() -> str:
    for ruta in _CHROMIUM_CANDIDATOS:
        if Path(ruta).exists():
            return ruta
    raise RuntimeError(
        "No encontré Edge ni Chrome. Instala uno o genera el PDF a mano desde el HTML."
    )


def a_pdf(md_path: Path, pdf_path: Path, espera_s: float = 6.0) -> None:
    """Genera el PDF. Deja también el HTML intermedio junto al PDF."""
    pdf_path = pdf_path.resolve()
    html = construir_html(md_path)
    html_path = pdf_path.with_suffix(".html")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")

    navegador = _buscar_navegador()
    # --virtual-time-budget da tiempo a MathJax a renderizar antes de imprimir.
    with tempfile.TemporaryDirectory() as perfil:
        subprocess.run(
            [
                navegador,
                "--headless",
                "--disable-gpu",
                f"--user-data-dir={perfil}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                f"--virtual-time-budget={int(espera_s * 1000)}",
                "--run-all-compositor-stages-before-draw",
                html_path.as_uri(),
            ],
            check=True,
            timeout=120,
        )
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convierte el informe Markdown a PDF.")
    parser.add_argument("--in", dest="entrada", type=Path, default=Path("report/informe.md"))
    parser.add_argument("--out", dest="salida", type=Path, default=Path("report/informe.pdf"))
    args = parser.parse_args(argv)

    if not args.entrada.exists():
        parser.error(f"No existe {args.entrada}")

    a_pdf(args.entrada, args.salida)
    if args.salida.exists():
        kb = args.salida.stat().st_size / 1024
        print(f"PDF generado: {args.salida} ({kb:.0f} KB)")
        return 0
    print("La conversión no produjo el PDF.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
