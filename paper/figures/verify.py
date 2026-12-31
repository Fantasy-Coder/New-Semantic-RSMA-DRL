"""Static checks on all figure artifacts. No training or simulator dependencies."""
from pathlib import Path
import csv
import hashlib
import subprocess
import sys
import zipfile
import re
import xml.etree.ElementTree as ET
import pymupdf as pdf
from PIL import Image

d = Path(__file__).resolve().parent
root = d.parents[1]
doc = pdf.open(root/"output/pdf/RSMA_V2X_Figures_CN.pdf")
assert doc.metadata["title"] == (d/"README.md").read_text(encoding="utf-8").splitlines()[0][2:]
assert len(doc)==len(doc.get_toc())==14
for page in doc:
    assert len(page.get_text())>350 and "\ufffd" not in page.get_text()
    assert len(page.get_drawings())>=5 and not page.get_images()
for la in ["en","cn"]:
    paths = sorted((d/la).glob("*.pdf"))
    assert len(paths)==11
    for p in paths:
        with pdf.open(p) as t:
            assert len(t)==1 and not t[0].get_images()
            assert abs(t[0].rect.width-515.52)<.001
            assert abs(t[0].rect.height-205.2)<.001
            assert all(f[1] in ("ttf","cff") for f in t[0].get_fonts()),p
            assert all(len(t.extract_font(f[0])[3])>0 for f in t[0].get_fonts()),p
        el=ET.parse(p.with_suffix(".svg"))
        assert all(not x.tag.endswith("image") for x in el.iter())
        with Image.open(p.with_suffix(".png")) as im:
            # PNG stores integer pixels per metre (600 dpi is 599.9988 after rounding).
            assert all(abs(z-600)<.01 for z in im.info["dpi"]) and im.size==(4296,1710)
            im.verify()
for f,k in [("ieee_figures.tex","figure*"),("ieee_tables.tex","table*")]:
    s=(d/f).read_text()
    assert s.count("{")==s.count("}") and s.count("$")%2==0
    assert s.count(r"\begin{"+k+"}")==s.count(r"\end{"+k+"}")==11
    assert len(set(re.findall(r"\\label\{(.+?)\}",s)))==11
    for p in re.findall(r"\\includegraphics\[.*?\]\{(.+?)\}",s):
        assert (d/p).exists(),p
    for group in s.split(r"\begin{tabular*}")[1:]:
        rows=[r for r in group.split(r"\end{tabular*}")[0].splitlines() if r.endswith(r"\\")]
        assert len({r.count("&") for r in rows})==1
print("Verified booklet, 22 PDF/SVG/PNG sets, and references in 11 figure and 11 table environments.")

if "--zip" in sys.argv:
    archive=root/"output/RSMA_V2X_Figures.zip"
    def frozen(path):
        return subprocess.check_output(["git","show","thesis-freeze-v1:"+path],cwd=root)
    with (d/"data/sources.csv").open(encoding="utf-8-sig") as f:
        inputs=list(csv.DictReader(f))
    assert len(inputs)==13
    paths=[p for p in d.rglob("*") if p.is_file() and
           p.suffix in (".md",".py",".pdf",".png",".svg",".tex",".csv")]
    paths.append(root/"output/pdf/RSMA_V2X_Figures_CN.pdf")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for p in sorted(paths):
            bundle.write(p,p.relative_to(root).as_posix())
        for row in inputs:
            data=frozen(row["git_path"])
            assert hashlib.sha256(data).hexdigest()==row["sha256"]
            bundle.writestr(row["git_path"],data)
        bundle.writestr("THESIS_MODEL_RESULTS_CN.md",(root/"THESIS_MODEL_RESULTS_CN.md").read_bytes())
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        print(archive,archive.stat().st_size,len(bundle.namelist()))
