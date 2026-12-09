"""Compile with original course artwork. Run from repository root."""
from pathlib import Path
import sys
import typst

repo = Path(__file__).resolve().parents[1]
course_root = repo.parents[2]
source = Path(sys.argv[1]) if len(sys.argv)>1 else repo/"report/main.typ"
output = Path(sys.argv[2]) if len(sys.argv)>2 else repo/"output/实验报告.pdf"
typst.compile(str(source), output=str(output),root=str(course_root),
              font_paths=[str(course_root/"模板/fonts")])
