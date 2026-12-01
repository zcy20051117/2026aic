from pathlib import Path
import sys, math
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
BUILD=Path(__file__).resolve().parent
OUT=ROOT/'output'/'航拍语义分割项目任务汇报.docx'
BUILD.mkdir(exist_ok=True); OUT.parent.mkdir(exist_ok=True)
FONT='C:/Windows/Fonts/msyh.ttc'
INK='#20384C'; BLUE='#286B9B'; TEAL='#087F83'; PALE='#EAF3F5'; GRAY='#607484'

def diagram(name, boxes, arrows, size=(1500,780)):
    im=Image.new('RGB',size,'white'); d=ImageDraw.Draw(im)
    for a,b in arrows:
        d.line([a,b],fill=GRAY,width=4)
        ang=math.atan2(b[1]-a[1],b[0]-a[0]); n=13
        d.polygon([b,(b[0]-n*math.cos(ang-.5),b[1]-n*math.sin(ang-.5)),(b[0]-n*math.cos(ang+.5),b[1]-n*math.sin(ang+.5))],fill=GRAY)
    for x,y,w,h,txt,fill in boxes:
        d.rounded_rectangle((x,y,x+w,y+h),radius=12,fill=fill,outline='#B9CDD5',width=2)
        lines=txt.split('\n'); f=ImageFont.truetype(FONT,28)
        for i,l in enumerate(lines):
            bb=d.textbbox((0,0),l,font=f); tw=bb[2]-bb[0]
            d.text((x+(w-tw)/2,y+(h-len(lines)*40)/2+i*40),l,font=f,fill=INK)
    p=BUILD/name; im.save(p); return p

arch=diagram('architecture.png',[
(500,20,500,75,'输入 RGB 图像 1024 × 1024',PALE),
(35,145,650,150,'DINOv3 ViT-L/16  完全冻结\n24 个 Transformer Block\n抽取第 5、12、18、24 层输出','#E8EDF2'),
(815,145,650,150,'空间先验模块 SPM  参与训练\n卷积提取局部结构与纹理\n建立步长 4、8、16、32 的空间特征',PALE),
(35,350,650,100,'四份 64 × 64 × 1024 特征\n不同深度  相同空间分辨率','#E8EDF2'),
(815,350,650,100,'Adapter  参与训练\n空间特征依次读取四层 DINO 特征',PALE),
(380,510,740,105,'对应尺度插值相加与归一化\n输出 256²、128²、64²、32² 四尺度特征',PALE),
(380,675,740,75,'Mask2Former → 八类逐像素预测',PALE)],
[((750,95),(360,145)),((750,95),(1140,145)),((360,295),(360,350)),((1140,295),(1140,350)),((685,400),(815,400)),((360,450),(520,510)),((1140,450),(980,510)),((750,615),(750,675))])
mask=diagram('mask2former.png',[
(20,30,430,105,'四尺度 Adapter 输出\n每层 1024 通道',PALE),
(535,30,940,105,'像素解码器  6 层多尺度可变形注意力\n步长 8、16、32 投影为 256 通道',PALE),
(535,200,480,110,'三尺度编码特征\n供查询解码器循环读取','#E8EDF2'),
(1080,200,395,110,'融合步长 4 分支\n生成 mask_features','#E8EDF2'),
(535,375,480,110,'100 个查询  9 层解码器\n掩码交叉注意力＋自注意力＋FFN',PALE),
(20,550,430,100,'类别头\n每查询 8 类＋no-object',PALE),
(535,550,940,100,'掩码头\n查询嵌入与 mask_features 点积得到区域掩码',PALE),
(340,710,850,75,'类别概率 × 掩码概率 → 跨查询求和 → argmax',PALE)],
[((450,82),(535,82)),((780,135),(780,200)),((1275,135),(1275,200)),((775,310),(775,375)),((775,485),(235,550)),((775,485),(870,550)),((1275,310),(1275,550)),((235,650),(500,710)),((1000,650),(1000,710))],size=(1500,820))
pseudo=diagram('pseudo_flow.png',[
(495,15,510,75,'测试图像  无人工真值参与',PALE),
(40,145,620,110,'DINOv3 预测\n输出类别与区域置信信息','#E8EDF2'),
(840,145,620,110,'SAM3 预测\n输出类别与 mask 置信信息',PALE),
(280,315,940,100,'根据 mask 置信度融合预测\n生成与图像对应的伪标签',PALE),
(280,475,940,100,'伪标签参与 SAM3 继续训练 5 个 epoch\n线上评分 70.40',PALE),
(280,635,940,100,'全量训练 DINOv3 ＋ 优化后 SAM3 结果融合\n最终线上评分 70.897',PALE)],
[((750,90),(350,145)),((750,90),(1150,145)),((350,255),(520,315)),((1150,255),(980,315)),((750,415),(750,475)),((750,575),(750,635))])

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname=FONT)
labels=['YOLO 基线','DINOv3 基线','DINOv3 改进','DINOv3 + trainadd','DINOv3 全量','SAM3 优化','SAM3 伪标签训练','最终融合']
values=[66.35,68.10,68.45,69.03,69.50,69.30,70.40,70.897]
fig,ax=plt.subplots(figsize=(9.5,4.5)); fig.patch.set_facecolor('white')
colors=[BLUE]*5+[TEAL]*2+['#B16A25']
ax.plot(range(8),values,color='#A8BAC7',lw=1.5,zorder=1)
ax.scatter(range(8),values,c=colors,s=55,zorder=2)
for i,v in enumerate(values): ax.annotate(f'{v:.3f}' if i==7 else f'{v:.2f}',(i,v),xytext=(0,10 if i!=5 else -19),textcoords='offset points',ha='center',fontsize=11,color=INK)
ax.set_xticks(range(8)); ax.set_xticklabels(labels,fontproperties=fp,fontsize=9,rotation=22,ha='right')
ax.set_ylabel('线上评分',fontproperties=fp,fontsize=11); ax.set_ylim(65.8,71.5)
ax.grid(axis='y',alpha=.22); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(BUILD/'scores.png',dpi=200); plt.close(fig)

doc=Document(); sec=doc.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2.05);sec.right_margin=Cm(2.05)
sec.footer_distance=Cm(.8)
for name,size,font in [('Normal',10.5,'宋体'),('Title',23,'Microsoft YaHei'),('Subtitle',11,'Microsoft YaHei'),('Heading 1',17,'Microsoft YaHei'),('Heading 2',12.5,'Microsoft YaHei'),('Caption',9,'宋体')]:
    st=doc.styles[name];st.font.name=font;st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),font)
    st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.2
    if name.startswith('Heading'):st.paragraph_format.space_before=Pt(9)
doc.styles['Normal'].paragraph_format.first_line_indent=Cm(.7)
doc.styles['Normal'].paragraph_format.widow_control=True
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=foot.add_run();fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');r._r.addnext(fld)

def p(t,style=None):return doc.add_paragraph(t,style)
def h(t,l=1):return doc.add_heading(t,l)
def page(t):doc.add_page_break();h(t)
def caption(t):
    z=p(t,'Caption');z.alignment=WD_ALIGN_PARAGRAPH.CENTER;z.paragraph_format.first_line_indent=0
def pic(path,w=16.5):
    z=doc.add_paragraph();z.paragraph_format.first_line_indent=0;z.alignment=WD_ALIGN_PARAGRAPH.CENTER
    z.add_run().add_picture(str(path),width=Cm(w));z.paragraph_format.space_after=Pt(2)
def pair(a,b,cap):
    z=doc.add_paragraph();z.paragraph_format.first_line_indent=0;z.alignment=WD_ALIGN_PARAGRAPH.CENTER
    z.add_run().add_picture(str(a),width=Cm(7.9));z.add_run('  ');z.add_run().add_picture(str(b),width=Cm(7.9));caption(cap)
def table(headers,rows,widths):
    t=doc.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    for rowidx,vals in enumerate([headers]+rows):
        cells=t.rows[0].cells if rowidx==0 else t.add_row().cells
        trpr=cells[0]._tc.getparent().get_or_add_trPr(); no=OxmlElement('w:cantSplit');trpr.append(no)
        if rowidx==0:rep=OxmlElement('w:tblHeader');trpr.append(rep)
        for j,(cell,txt) in enumerate(zip(cells,vals)):
            cell.width=Cm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text=str(txt);pr=cell._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DDECF2' if rowidx==0 else ('F5F8FA' if rowidx%2==0 else 'FFFFFF'));pr.append(shade)
            margins=OxmlElement('w:tcMar')
            for side in ('top','left','bottom','right'):
                e=OxmlElement('w:'+side);e.set(qn('w:w'),'85');e.set(qn('w:type'),'dxa');margins.append(e)
            pr.append(margins)
            for z in cell.paragraphs:
                z.paragraph_format.first_line_indent=0;z.paragraph_format.space_after=Pt(0);z.paragraph_format.line_spacing=1.1
                if j>0:z.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for r in z.runs:r.font.size=Pt(9.5);r.bold=rowidx==0
    borders=OxmlElement('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    t._tbl.tblPr.append(borders)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

p('航拍图像语义分割项目任务汇报','Title')
p('DINOv3 训练优化与 SAM3 伪标签融合实验','Subtitle')
p('项目总结  2026 年 10 月','Subtitle')
p('本项目围绕无人机低空航拍图像的八类语义分割展开，完成了 YOLO 基线、SAM3 与 DINOv3 的迁移探索，并重点研究冻结 DINOv3 主干后的多尺度适配、Mask2Former 训练及退化样本增强。后期进一步优化 SAM3 提示词与训练权重，通过双模型预测生成伪标签，对 SAM3 继续训练，最终融合全量训练 DINOv3 与 SAM3 的预测，线上评分达到 70.897。')
h('一 赛题介绍与任务目标')
h('任务背景与输入输出',2)
p('赛题面向精准农业、城市测绘、应急安防和环境监测等低空视觉场景。目标是为航拍图像中的每一个像素分配地物类别，形成可用于区域统计与场景理解的语义标签图。数据来源于公开无人机数据集、部分遥感图像，以及南京航空航天大学工信部重点实验室自采数据，已完成统一清洗、类别映射和图块切分。[1]')
table(['项目','具体要求'],[
['输入图像','1024 × 1024 像素 RGB 航拍图像'],
['有效类别','背景、建筑、道路、水体、裸地、植被、农田、车辆'],
['标签体系','共 9 个 ID，含忽略类；有效评测类别为 8 类'],
['输出形式','与输入同名、同尺寸的单通道 PNG 标签图'],
['评价指标','mIoU，忽略类不参与计算'],
['交付内容','预测 ZIP；复赛起另需复现环境、代码及技术方案文件']],[3.3,13.6])
p('各类别交并比定义为 IoU = TP / (TP + FP + FN)，mIoU 为八个有效类别 IoU 的算术平均。该指标让不同类别具有相同的最终计分权重，因此大面积类别表现良好，并不代表小目标或少数类别问题已解决。项目代码使用“裸地”和“植被”的名称，分别对应赛题中的“荒地”和“森林”类别。')

page('二 数据集特点与任务难点')
table(['数据部分','图像数量','用途'],[['官方训练集','6996','提供像素级标注'],['Test1','500','初赛评测'],['Test2','1300','复赛评测'],['Test3','1794','与 Test1、Test2 合并为 3594 张半决赛数据']],[4,3,9.9])
pair(Path('D:/aic/useless/dataset/train/train/images/0300.png'),Path('D:/aic/useless/dataset/train/train/images/4500.png'),'图 1 训练图像示例  左为道路与建筑场景  右为农田与水体场景')
p('道路场景中，车辆只占很少像素，且与阴影、路面纹理相邻；农田场景中，水体、田块与自然植被相互交错。两类场景呈现不同的目标尺度和类别比例，要求模型兼顾局部细节与较大范围的上下文。')
h('主要难点',2)
p('样本有限与分布差异。虽然官方训练集包含 6996 张图像，但分摊到不同地物、拍摄条件和困难场景后，有效覆盖仍然有限。赛题明确指出测试子集存在类别比例与场景分布变化，单一验证划分不能完全代表线上难度。')
p('小目标与细碎边界。车辆、窄路及零散地物容易在下采样过程中丢失，预测既要识别类别，也要保持边界与空间位置。困难类别混淆则集中体现在裸地、农田与植被等区域，其颜色、纹理及季节外观可能相近。')
p('低画质测试图像。项目观察到部分测试图像模糊、细节不足。若训练主要依赖清晰纹理，模型在这些图像上可能失效，因此后续专门构建了保留原标签的退化训练样本。')

page('三 模型探索与整体技术路线')
h('零样本评估',2)
p('项目首先在原 Fold0 的 1399 张图像上进行零样本评估，观察预训练表示直接迁移到航拍类别体系的效果。以下结果属于早期探索，不与后期微调成绩混用。[2]')
table(['模型与评估路径','本地 mIoU','设置说明'],[
['YOLO26l-sem','13.01%','预训练类别映射到赛题类别'],['SAM3','41.53%','固定文本提示词，无训练和提示词调优'],['DINOv3 与 DINO.txt','36.03%','通过文本对齐扩展进行零样本分类']],[6,3,7.9])
p('三者的类别对齐方式不同。YOLO 的 Cityscapes 预训练类别缺少水体、裸地和农田的直接对应项；DINOv3 的零样本结果来自 DINO.txt 文本对齐路径，不等同于后续 Adapter 与 Mask2Former 的监督训练模型。因此，这组数字用于判断初始迁移表现，不能据此推断各模型训练后的性能上限。')
h('YOLO 基线与模型分工',2)
p('YOLO 用于快速建立可训练、可验证、可提交的基线，通过简单数据增强与参数迭代，本地验证 mIoU 达到 80.13%，线上评分为 66.35。较大的本地与线上差异促使项目将重点转向预训练视觉表示的适配与场景泛化。')
p('DINOv3 路线保留冻结的视觉主干，训练空间适配与分割模块，形成稳定的地物分割模型。SAM3 路线利用文本提示进行类别表达，通过提示词和训练权重调整改善预测，并在后期承担伪标签学习与联合预测的角色。本文统称该路线为 SAM3；后期本地训练包采用 SAM3.1 实现。')
h('从单模型改进到联合预测',2)
table(['阶段','主要工作','线上评分'],[['基线探索','YOLO 调参与简单增强','66.35'],['DINOv3 优化','裸地优化、trainadd、扩大训练比例','最高 69.50'],['SAM3 优化','提示词与训练权重迭代','69.30'],['伪标签学习','双模型置信度融合后训练 SAM3 5 轮','70.40'],['最终融合','全量 DINOv3 与 SAM3 预测融合','70.897']],[3.1,10.3,3.5])
p('两次融合的目的不同：第一次将模型预测转化为额外监督，用于训练 SAM3；第二次组合已有模型的预测，直接生成最终提交结果。')

page('四 DINOv3 模型结构与训练方案')
h('冻结主干与多尺度适配',2)
p('模型采用 DINOv3 ViT-L/16。1024 × 1024 输入按 16 × 16 patch 划分，得到 4096 个 patch token，特征维度为 1024。主干由 24 个 Transformer Block 组成，使用 16 头自注意力、RoPE 位置编码及 MLP。项目冻结主干参数，在 eval 状态与 no_grad 下提取特征，训练时更新 Adapter 和整个 Mask2Former 分割头。[3]')
pic(arch);caption('图 2 冻结 DINOv3 与可训练空间分支的特征流')
p('选取索引 [4, 11, 17, 23]，对应第 5、12、18、24 个 Block 的输出。四份特征均为 64 × 64 × 1024，差别是网络深度。SPM 直接从图像提取局部空间信息，建立步长 4、8、16、32 的四尺度特征，承担细节与分辨率适配。')
p('Adapter 将步长 8、16、32 的空间特征加入尺度标识并拼接，依次通过可变形注意力读取四份 DINOv3 特征。交互更新空间特征流，不将更新后的 token 写回冻结主干。交互结束后，上采样 C₂ 与 C₁ 相加，再将四份 DINOv3 特征分别插值到对应尺度，与空间特征逐元素相加并归一化。')
p('融合没有手工指定各层的比例系数。可学习的注意力与空间分支决定信息提取方式，对应尺度相加则保留预训练特征的直接路径。这样，解码器同时获得不同深度的语义信息和多分辨率空间表示。')

page('四 DINOv3 模型结构与训练方案 续')
h('Mask2Former 解码结构',2)
pic(mask,w=15.8);caption('图 3 Mask2Former 像素解码与查询预测过程')
p('像素解码器将三个低分辨率尺度投影到 256 通道，经 6 层多尺度可变形注意力编码器融合，再结合步长 4 分支形成高分辨率 mask_features。查询解码器使用 100 个可学习查询、9 层解码和 8 个注意力头，分别预测类别与区域掩码。最终将类别概率与上采样后的掩码概率相乘、跨查询求和，并逐像素取最大类别。[3]')
h('训练目标与主要参数',2)
p('训练将每张图中出现的类别转换为二值掩码集合，经匈牙利匹配建立查询与目标对应关系。总损失为 2 × 分类交叉熵 + 5 × 掩码 BCE + 5 × Dice + 解码器辅助监督。裸地类别权重 1.5 作用于分类交叉熵，无目标类别权重为 0.1。')
table(['参数','V4 配置','参数','V4 配置'],[['优化器','AdamW','基础学习率','1 × 10⁻⁴'],['权重衰减','0.05','有效 batch','8（4 × 2 次累积）'],['预热','3 轮','后续调度','Polynomial，power 0.9'],['最低学习率','1 × 10⁻⁶','精度与裁剪','BF16，最大范数 1.0'],['最大轮数','50','早停耐心','8 轮'],['随机种子','42','掩码采样点数','12544']],[3.1,5.35,3.1,5.35])
p('上述参数对应保留独立验证集的 V4 配置。该阶段以验证 mIoU 选择 best 模型；最大轮数是配置上限，不代表每次都训练满 50 轮。后期全量训练不再保留独立验证集，因此不沿用这一验证成绩口径。')

page('五 模型优化与联合训练方法')
h('裸地优化与退化样本训练',2)
p('针对裸地表现较弱的问题，项目同时调整分类损失、抽样频率和局部区域的呈现方式。除将裸地分类权重设为 1.5 外，还按照裸地像素占整图的比例，增加小面积裸地样本被抽到的机会，并通过裸地引导裁剪放大有效区域。')
table(['裸地占比','相对采样权重','定向裁剪策略'],[['0','1.0','不裁剪'],['大于 0 至约 1.48%','2.0','70% 概率裁剪 512 × 512'],['约 1.48% 至 4.71%','1.75','70% 概率裁剪 768 × 768'],['约 4.71% 至 14.19%','1.25','不使用定向裁剪'],['超过约 14.19%','1.0','不使用定向裁剪']],[5.3,4,7.6])
p('裁剪以随机选取的裸地像素为中心并限制在图像边界内，随后恢复到 1024 × 1024；标签采用最近邻插值以保持类别 ID。训练同时采用由旋转与镜像构成的 D4 几何增强。采样权重控制抽样概率，采用有放回抽样，不等同于每张图固定重复若干次。')
pair(Path('D:/aic/useless/dataset/train/train/images/0557.png'),Path('D:/aic/useless/dataset/scene_processed_all_v1/images/agricultural_0557_heavy.png'),'图 4 trainadd 示例  左为原始训练图  右为保留几何位置的退化版本')
p('trainadd 从训练图像中选取相似场景制作退化版本，模拟模糊、低细节等测试条件，并复用原始标签。V4 配置包含 5464 张原图与 1024 张退化图，共 6488 个训练样本，验证集为 1368 张。原始打包脚本记录 1027 张，清理后实际使用 1024 张，二者属于不同处理阶段。')
p('当前 V4 对原图和退化图使用相同损失形式，没有另设 trainadd 来源损失系数。后期进一步提高训练数据比例，使用全量标注数据训练 DINOv3，线上评分达到 69.50；该阶段未保留独立验证集。')

page('五 模型优化与联合训练方法 续')
h('SAM3 提示词与训练权重迭代',2)
p('SAM3 的类别预测依赖文本表达。项目将初始类别名逐步调整为更贴近航拍视角和目标外观的描述，并结合训练权重优化，线上评分达到 69.30。提示词迭代后的结果属于调优结果，与第三节严格零样本评估分开记录。[4]')
table(['类别','后期配置中的提示词'],[['建筑','a building with a visible roof'],['道路','road'],['水体','bodies of water such as lakes, rivers, ponds, and reservoirs'],['裸地','open bare land'],['植被','natural vegetation including trees, shrubs, and grass'],['农田','farmland'],['车辆','individual parked or moving vehicles with visible well-defined roofs']],[2.5,14.4])
p('建筑和车辆描述强调可见屋顶，水体与植被描述补充类别包含的对象范围，旨在减少通用词语与航拍地物定义之间的偏差。配置为七个前景类别提供提示词；背景由分割流程处理，不将背景缺少显式提示词解释为缺少背景输出。')
h('不同权重的作用边界',2)
p('类别损失权重控制不同类别误差的训练贡献；样本损失权重控制某张图或某类数据来源的贡献；采样权重控制样本被抽中的概率。SAM3 代码支持按质量清单读取逐图 loss_weight，也支持为补充数据设置统一来源系数。这些配置表达的是预设权重，不代表每个 epoch 自动根据损失重新计算权重。')
p('后期 E17 配置使用 sqrt_inv 类别权重方案，伪标签补充数据的来源损失系数为 0.5；若样本自身带有权重，两者相乘。该次配置未开启 rare_aware_sampling，样本贡献主要通过损失权重及数据来源配比控制。[4]')
p('这份 SAM3 训练配置的每卡 batch size 为 1，训练循环使用批次平均样本权重乘总损失，能在该设置下表达逐图权重。提示词决定模型如何理解目标类别，权重影响不同监督信号对参数更新的贡献，两者共同构成这阶段的优化。现有实验记录呈现组合效果，尚不能拆分出各自的独立增益。')

page('五 模型优化与联合训练方法 续')
h('双模型伪标签与最终融合',2)
pic(pseudo,w=15.8);caption('图 5 从双模型预测到伪标签训练和最终结果融合')
p('首先，使用 DINOv3 与 SAM3 对测试图像分别推理，结合 mask 置信度融合预测，生成与输入图像对应的伪标签。这里的监督来自模型输出，不来自测试集人工真值。随后将伪标签交给 SAM3 继续训练 5 个 epoch，线上评分达到 70.40。')
p('该过程让 SAM3 学习目标场景中的模型预测信息，但伪标签本身仍可能包含错误。后期训练脚本通过补充数据来源权重控制其贡献：E17 的补充损失系数为 0.5，伪标签监督类别设置为 1、2、3、4、6、7、8，未纳入裸地 ID 5。[4]')
p('E17 训练包中的伪标签图像来自 Test1，预测提交记录对应 Test2。该阶段利用模型在目标场景上的预测构建额外监督，再观察继续训练后的模型在另一测试划分上的线上表现。伪标签生成与最终评测的数据范围由各自的图像清单确定。')
p('最后，将全量训练的 DINOv3 与优化后的 SAM3 做结果级融合，得到最终预测标签图，线上评分达到 70.897。结果级融合组合的是模型预测，不是把两个模型的参数权重直接平均。第一次融合服务于训练监督，第二次融合服务于最终预测，两者在流程上明确分开。')

page('六 实验结果与分析')
h('各阶段结果汇总',2)
table(['实验版本','本地验证 mIoU','线上评分'],[
['YOLO 基线','80.13%','66.35'],['DINOv3 基线','79.80%','68.10'],['DINOv3 改进版','80.00%','68.45'],['DINOv3 加入 trainadd','81.30%','69.03'],['DINOv3 全量训练','无独立验证集','69.50'],['SAM3 提示词与权重优化','未列独立验证值','69.30'],['SAM3 伪标签训练 5 轮','不列拟合指标','70.40'],['最终结果融合','未列独立验证值','70.897']],[8.3,5.1,3.5])
p('本地 mIoU 统一换算为百分数，线上评分保留实验记录中的显示单位与精度。全量 DINOv3 没有保留验证集；SAM3 后期 E17 使用相同划分参与训练与评估，因此其本地数值属于拟合表现，本表不将其作为独立泛化成绩。')
pic(BUILD/'scores.png');caption('图 6 各实验阶段线上评分  连线仅表示记录顺序')
p('图中 SAM3 与 DINOv3 属于不同模型分支，横轴并非同一模型连续训练轮数。早期零样本使用 1399 张验证图像，V4 使用清理后的 1368 张验证图像，各版本数据划分并不完全一致。线上各记录的测试阶段也需随提交记录区分，因此该图用于呈现项目进展，不视为严格控制变量的消融实验。')

page('六 实验结果与分析 续')
h('结果变化及其解释',2)
p('从基线表现看，YOLO 本地验证达到 80.13%，但线上为 66.35；DINOv3 基线本地为 79.80%，线上为 68.10。本地分数更高的模型未必在线上更好，说明模型选择不能只依赖单一划分的验证排名。场景分布、类别比例和图像质量都是解释差异时需要考虑的因素。')
p('DINOv3 的裸地权重、采样与增强组合调整后，线上记录从 68.10 变为 68.45；加入 trainadd 后为 69.03；扩大训练比例并采用全量训练后为 69.50。结果支持继续关注数据覆盖与退化场景适配，但由于各阶段可能同时改变训练条件，不能把所有变化归结为单一参数的作用。')
p('SAM3 提示词与训练权重优化后的线上评分为 69.30，伪标签继续训练后的记录为 70.40，两条记录数值相差 1.10 分。最终融合为 70.897，相对 70.40 的数值差为 0.497 分。这些差值只有在评测数据及评分口径一致时才可解释为可比提升。')
p('融合结果高于已记录的单模型结果，与两个模型存在互补错误这一解释相符。DINOv3 提供监督适配后的多尺度地物表征，SAM3 结合文本类别表达及后期伪标签训练。现有总体分数不能直接证明提升集中在车辆、裸地或某类模糊场景，逐类别贡献仍需对应预测和标签才能量化。')
h('七 项目总结')
p('本项目完成了从通用模型迁移探索到航拍分割方案优化的完整实验过程。YOLO 建立初始基线；DINOv3 通过冻结主干、训练 Adapter 与 Mask2Former，将预训练语义特征与局部空间信息结合；裸地类别优化、退化样本训练和扩大训练数据比例进一步改善线上表现，全量训练版本达到 69.50。')
p('SAM3 经过提示词与训练权重迭代达到 69.30。随后利用 DINOv3 与 SAM3 的置信度融合生成伪标签，继续训练 SAM3 5 个 epoch，线上评分达到 70.40；最终融合全量 DINOv3 与 SAM3 的预测，项目最终线上评分达到 70.897。整个过程表明，模型结构、训练数据覆盖和监督质量需要结合起来考虑，线上表现的改善来自多阶段方法与数据策略的共同作用。')
h('资料来源',2)
for t in [
'[1] 无人机低空航拍图像语义分割 赛题说明 PDF，第 1 至 5 页。',
'[2] 项目零样本记录：0样本.txt；SAM3 Fold0 Strict Zero-shot Report；DINOv3 ViT-L/16 DINO.txt Zero-shot Evaluation。',
'[3] 2026aic/v4_base：baseline_v1.yaml；adapter.py；pixel_decoder.py；mask2former.py；criterion.py；augmentation.py；sampling.py。',
'[4] aic_e17_model_and_training_code：提示词配置、训练启动脚本、resolved_args.json、数据与训练实现及 README。',
'[5] 项目实验成绩汇总记录，更新至 2026 年 10 月 30 日。']:
    z=p(t);z.paragraph_format.first_line_indent=0
    for r in z.runs:r.font.size=Pt(8.5)
doc.core_properties.title='航拍图像语义分割项目任务汇报'
doc.core_properties.subject='DINOv3 训练优化与 SAM3 伪标签融合实验'
doc.core_properties.author=''
doc.styles['Subtitle'].font.italic=False
for tree in (doc.styles.element,doc.element):
    for border in list(tree.iter(qn('w:pBdr'))):border.getparent().remove(border)
doc.save(OUT)
print(OUT)
