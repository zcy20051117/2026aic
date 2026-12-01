from pathlib import Path
import os,sys,importlib.util
root=Path(__file__).resolve().parents[1]
dep=Path('C:/Users/张晨昱/.cache/codex-runtimes/codex-primary-runtime/dependencies')
os.environ['PATH']=str(dep/'native/poppler/Library/bin')+os.pathsep+str(dep/'native/poppler/bin')+os.pathsep+os.environ['PATH']
skill=Path('C:/Users/张晨昱/.codex/plugins/cache/openai-primary-runtime/documents/26.1026.10807/skills/documents/render_docx.py')
spec=importlib.util.spec_from_file_location('render_docx',skill)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def word_exported(*a,**k):return str(root/'report_build/word_render.pdf'),'Exported by Microsoft Word after bundled renderer reported missing LibreOffice on Windows.'
mod.convert_to_pdf=word_exported
images=mod.rasterize(str(root/'output/航拍语义分割项目任务汇报.docx'),str(root/'report_build/render'),130,False,False)
from pypdf import PdfReader
d=PdfReader(root/'report_build/word_render.pdf')
for i,p in enumerate(d.pages):
    t=p.extract_text(); print(i+1,len(t),t[:65].replace('\n',' '))
print('Rendered',len(images))
