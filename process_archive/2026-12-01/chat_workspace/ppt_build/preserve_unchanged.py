from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET
import sys

source, edited, output = sys.argv[1:]
parts = {f'ppt/slides/slide{i}.xml' for i in (2, 6)}
parts |= {f'ppt/notesSlides/notesSlide{i}.xml' for i in (2, 6)}
with ZipFile(source) as a, ZipFile(edited) as b:
    # These slides contain only native text, shapes and a table. Retain original
    # layouts, notes relationships, charts, embedded workbook and all media.
    for i in (2, 6):
        for name in (f'ppt/slides/slide{i}.xml', f'ppt/notesSlides/notesSlide{i}.xml'):
            root = ET.fromstring(b.read(name))
            rel_ns = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
            assert not any(k.startswith(rel_ns) for e in root.iter() for k in e.attrib), name
    with ZipFile(output, 'w', ZIP_DEFLATED) as out:
        for item in a.infolist():
            out.writestr(item, b.read(item.filename) if item.filename in parts else a.read(item.filename))
with ZipFile(source) as a, ZipFile(output) as b:
    changed = {n for n in a.namelist() if a.read(n) != b.read(n)}
    assert changed == parts, changed
    assert b.testzip() is None
print('Preserved every package part except slides 2, 6 and their speaker notes.')
