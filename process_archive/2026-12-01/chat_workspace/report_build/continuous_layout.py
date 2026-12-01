from pathlib import Path
from shutil import copy2
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

root=Path(__file__).resolve().parents[1]
path=root/'output/航拍语义分割项目任务汇报.docx'
backup=root/'report_build/分页版备份.docx'
if not backup.exists():copy2(path,backup)
doc=Document(path)
for p in list(doc.paragraphs):
    if p.style.name.startswith('Heading') and p.text.strip().endswith(' 续'):
        p._element.getparent().remove(p._element)
        continue
    for br in list(p._element.iter(qn('w:br'))):
        if br.get(qn('w:type'))=='page':br.getparent().remove(br)
    p.paragraph_format.page_break_before=False
    if not p.text.strip() and not list(p._element.iter(qn('w:drawing'))):
        if p._element.find('.//'+qn('w:sectPr')) is None:
            p._element.getparent().remove(p._element)
            continue
    if list(p._element.iter(qn('w:drawing'))):
        p.paragraph_format.keep_with_next=True
    elif p.style.name=='Caption':
        p.paragraph_format.keep_with_next=False
        p.paragraph_format.space_after=Pt(6)
for st in doc.styles:
    if st.type==1:st.paragraph_format.page_break_before=False
# Let the explanation fill the preceding page before the indivisible diagram.
cap=next(p for p in doc.paragraphs if p.text.startswith('图 2 '))
figure=cap._element.getprevious()
for prefix in ('选取索引 [4, 11, 17, 23]','Adapter 将步长','融合没有手工指定'):
    para=next(p for p in doc.paragraphs if p.text.startswith(prefix))
    figure.addprevious(para._element)
cap=next(p for p in doc.paragraphs if p.text.startswith('图 4 '))
figure=cap._element.getprevious()
for prefix in ('trainadd 从训练图像','当前 V4 对原图'):
    para=next(p for p in doc.paragraphs if p.text.startswith(prefix))
    figure.addprevious(para._element)
for p in doc.paragraphs:
    prev=p._element.getprevious()
    if prev is not None and prev.tag==qn('w:tbl'):
        p.paragraph_format.space_before=Pt(5)
doc.save(path)
print('Removed explicit page breaks, repeated continuation headings and empty paragraphs.')
