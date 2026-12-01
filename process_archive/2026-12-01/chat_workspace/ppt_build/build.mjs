import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const workspace = path.resolve(import.meta.dirname, '..');
process.env.RUNTIME_NODE_MODULES = 'C:/Users/张晨昱/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const build = import.meta.dirname;
const skill = 'C:/Users/张晨昱/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11348/skills/presentations';
const py = 'C:/Users/张晨昱/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const { applyPresentationChartFont, finalizePresentation } = await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const F = 'Microsoft YaHei';
const C = {ink:'#142C42',muted:'#536778',blue:'#286B9B',teal:'#087F83',light:'#EAF3F5',gray:'#DDE5EB',bg:'#F8FAFC',orange:'#BC6A24',white:'#FFFFFF'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const data='D:/aic/useless/dataset';
await fs.mkdir(path.join(build,'previews'),{recursive:true});
await fs.mkdir(path.join(workspace,'output'),{recursive:true});
let serial=0;
function text(s,t,x,y,w,h,size=26,color=C.ink,bold=false,align='left'){
 const q=s.shapes.add({name:`text-${++serial}`,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 q.text=t;q.text.style={typeface:F,fontSize:size,color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0};return q;
}
function box(s,t,x,y,w,h,fill=C.light,color=C.ink,size=25){
 const q=s.shapes.add({name:`node-${++serial}`,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:C.gray,width:1}});
 q.text=t;q.text.style={typeface:F,fontSize:size,color,bold:true,alignment:'center',verticalAlignment:'middle',insets:10,autoFit:'none'};return q;
}
function arrow(s,a,b,from='right',to='left',color=C.muted){return s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{fill:color,width:2},tail:{type:'triangle',width:'sm',length:'sm'}});}
function line(s,x,y,w,color=C.gray){s.shapes.add({geometry:'connector',kind:'straight',position:{left:x,top:y,width:w,height:0},line:{fill:color,width:1}});}
function slide(title,num,notes){const s=p.slides.add();s.background.fill=C.bg;text(s,title,60,42,1160,65,43,C.ink,true);text(s,String(num).padStart(2,'0'),1170,668,50,28,18,C.muted,false,'right');s.speakerNotes.text=notes;return s;}
async function photo(s,file,x,y,w,h,fit='contain') {const b=await fs.readFile(file); return s.images.add({name:path.basename(file),blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:file.endsWith('.jpg')?'image/jpeg':'image/png',alt:path.basename(file),fit,position:{left:x,top:y,width:w,height:h}});}
function table(s,values,x,y,width,height,widths,size=24){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,columnWidths:widths,values});
 t.borders.assign({fill:C.gray,width:1,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.ink:r===values.length-1?C.light:C.white;cell.text.style={typeface:F,fontSize:size,color:r===0?C.white:C.ink,bold:r===0,verticalAlignment:'middle',insets:12};}
 return t;
}
function chart(s,categories,values,x,y,w,h,max=1){
 const ch=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series:[{name:'mIoU',values,fill:C.teal,points:values.map((_,i)=>({idx:i,fill:i===values.length-1?C.teal:C.blue})),valuesFormatCode:'0.00%'}],hasLegend:false,barOptions:{direction:'column',grouping:'clustered',gapWidth:120},xAxis:{textStyle:{fontSize:22,fill:C.ink},line:{fill:C.gray,width:1}},yAxis:{min:0,max,majorUnit:max===0.5?0.1:0.2,numberFormatCode:'0%',textStyle:{fontSize:19,fill:C.muted},majorGridlines:{fill:C.gray,width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.00%',textStyle:{fontSize:25,bold:true,fill:C.ink}},chartFill:C.bg,plotAreaFill:C.bg,chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0}});
 applyPresentationChartFont(ch,{fontFamily:F});return ch;
}

// 1. Cover
{
 const s=p.slides.add();s.background.fill=C.ink;
 await photo(s,`${data}/train/train/images/2500.png`,650,0,630,720,'cover');
 text(s,'无人机低空航拍\n图像语义分割',60,145,585,180,59,C.white,true);
 text(s,'DINOv3 方案与实验总结',64,375,560,62,32,'#BFE3E6');
 text(s,'模型选型 · 特征融合 · 退化样本训练',64,470,550,54,25,'#D6E3ED');
 text(s,'2026 AIC 算法挑战赛',64,620,550,36,22,'#D6E3ED');
 s.speakerNotes.text='讲解约 15 秒。今天汇报无人机低空航拍语义分割的几条尝试。先简要介绍赛题和数据，再比较三种模型的零样本结果，重点介绍冻结 DINOv3 主干后的特征融合、分割训练和 trainadd 退化样本训练。\n图片来源：D:/aic/useless/dataset/train/train/images/2500.png。';
}
// 2. Task
{
 const s=slide('赛题任务与评价方式',2,'讲解约 30 秒。赛题要求对 1024×1024 航拍图像逐像素分类，得到与原图同尺寸的单通道标签图。训练集共 6,996 张，评价使用八个有效类别的平均交并比，忽略类不参与。关键在于跨场景、跨分布的泛化。\n来源：D:/aic/无人机低空航拍图像语义分割-2.pdf，第 1–4 页。类别名称沿用项目实现，Vegetation 对应自然植被。');
 text(s,'6,996',60,152,360,85,66,C.teal,true);text(s,'张标注训练图像',64,244,350,40,28);
 text(s,'1024 × 1024',480,160,700,80,55,C.ink,true);text(s,'RGB 图像输入，逐像素输出语义类别',484,246,710,42,28);
 line(s,60,321,1160);
 text(s,'8 个有效类别',60,358,310,50,32,C.ink,true);
 text(s,'背景    建筑    道路    水体\n裸地    植被    农田    车辆',420,355,770,115,30);
 text(s,'mIoU',60,530,300,65,48,C.teal,true);
 text(s,'忽略类不计入评价\n重点考察不同测试场景下的分割表现',420,525,760,105,27);
}
// 3. Data and challenges
{
 const s=slide('数据集示例与主要难点',3,'讲解约 50 秒。左侧两张真实训练图分别展示城市场景和农田、水体场景。这里的小样本主要指部分类别的有效监督不足，而非只有少数几张训练图。车辆像素约占 0.77%，裸地约占 1.81%。小目标容易在下采样后丢失，裸地、农田与背景存在外观混淆，测试图像中的低画质会进一步削弱边缘与纹理。\n来源：D:/aic/useless/dataset_audit/outputs/DATASET_AUDIT_REPORT.md。像素占比口径为全部标签像素。图像来源：D:/aic/useless/dataset/train/train/images/0300.png、4500.png。模糊测试图像观察由用户提供。');
 await photo(s,`${data}/train/train/images/0300.png`,60,159,335,335);
 await photo(s,`${data}/train/train/images/4500.png`,425,159,335,335);
 text(s,'城市场景',60,512,335,38,27,C.ink,true);text(s,'农田与水体场景',425,512,335,38,27,C.ink,true);
 text(s,'道路、建筑与车辆',60,556,335,35,23,C.muted);text(s,'大区域与细碎边界并存',425,556,335,35,23,C.muted);
 const items=[['有效样本不足','车辆像素 0.77%，裸地 1.81%'],['小目标','车辆与细窄区域容易漏分'],['困难样本','裸地、农田与背景外观混淆'],['部分测试图像模糊','边缘和纹理信息减弱']];
 items.forEach(([a,b],i)=>{text(s,a,810,154+i*113,410,38,29,C.teal,true);text(s,b,810,197+i*113,410,48,23);});
}
// 4. zero-shot
{
 const s=slide('三个模型的零样本结果',4,'讲解约 35 秒。原 Fold0 的 1,399 张图像上，YOLO 为 13.01%，SAM3 为 41.53%，DINOv3 加 DINO.txt 为 36.03%。这里只展示初始迁移表现。YOLO 的 Cityscapes 预训练类别需要映射，缺少水体、裸地、农田直接对应类；DINOv3 通过 DINO.txt 获得文本对齐。三者实现路径不同，不能只凭数值推断同等训练后的上限。\n来源：D:/aic/useless/0样本.txt；D:/aic/useless/sam3_zero_stage/ZERO_SHOT_REPORT_batched.md；D:/aic/useless/audit_dinov3_full1024_b4_20260912/ZERO_SHOT_REPORT.md。');
 text(s,'原 Fold0 验证集，共 1,399 张',60,122,1160,42,25,C.muted);
 chart(s,['YOLO26l-sem','SAM3','DINOv3＋DINO.txt'],[0.130057,0.415286,0.36034343],70,180,1130,365,0.5);
 text(s,'YOLO：预训练类别映射    SAM3：类别文本提示    DINOv3：DINO.txt 文本对齐',60,584,1160,40,23);
 text(s,'均未使用 AIC 标注训练；零样本机制与预训练类别覆盖不同。',60,631,1100,30,20,C.muted);
}
// 5. selection
{
 const s=slide('初步尝试与模型选择',5,'讲解约 35 秒。YOLO 用于建立基线，调整训练参数，增加简单的数据增强，包括翻转、轻微缩放和平移、颜色扰动。SAM3 零样本表现不错，但训练开销较大，最终没有采用。后续重点是 DINOv3：保留冻结主干的预训练表征，训练 Adapter 和 Mask2Former 完成领域适配。\n来源：用户确认的方案取舍；D:/aic/useless/backups/yolo26l_sem_baseline_v2.yaml；D:/aic/2026aic/v4_base/aic_dino_m2f/models/adapter.py。');
 const rows=[['YOLO26l-sem','建立基线','调整参数，加入简单增强\n翻转、轻微缩放平移、颜色扰动'],['SAM3','未继续采用','零样本表现较好\n训练开销较大'],['DINOv3','主要方案','冻结 backbone\n训练 Adapter 与 Mask2Former']];
 rows.forEach((r,i)=>{const y=165+i*151;text(s,r[0],60,y,300,52,35,i===2?C.teal:C.ink,true);text(s,r[1],60,y+57,300,38,24,C.muted);text(s,r[2],435,y+5,760,96,29);if(i<2)line(s,60,y+125,1160);});
}
// 6. architecture
{
 const s=slide('DINOv3 总体结构与训练范围',6,'讲解约 55 秒。输入图像走两条路径。冻结的 DINOv3 ViT-L/16 提取四个深度的语义特征，可训练的空间先验模块提取局部细节。Adapter 将两条路径融合成四尺度特征，再交给 Mask2Former。Mask2Former 的像素解码器进行多尺度融合，查询解码器预测类别与掩码。需要强调训练的不只有最后分类层，Adapter、空间先验和分割头均参与训练。冻结主干采用 requires_grad=False、eval 和 no_grad，不更新主干权重。\n来源：D:/aic/2026aic/v4_base/aic_dino_m2f/models/adapter.py、model.py、mask2former.py、pixel_decoder.py；D:/aic/2026aic/v4_base/configs/baseline_v1.yaml。');
 text(s,'灰色模块冻结，蓝绿色模块参与训练',60,124,1160,40,25,C.muted);
 const inp=box(s,'输入图像\n1024 × 1024',60,290,190,105,C.white);
 const dino=box(s,'DINOv3 ViT-L/16\n主干冻结',320,195,310,110,'#E3E9EE',C.ink,27);
 const spm=box(s,'空间先验模块 SPM\n卷积提取局部特征',320,395,310,110,C.light,C.teal,27);
 const ad=box(s,'Adapter\n融合为四尺度特征',700,290,255,110,C.light,C.teal,27);
 const out=box(s,'Mask2Former\n八类分割',1025,290,195,110,C.light,C.teal,25);
 s.shapes.connect(inp,dino,{fromSide:'top',toSide:'left',kind:'elbow',line:{fill:C.muted,width:2},tail:{type:'triangle'}});
 s.shapes.connect(inp,spm,{fromSide:'bottom',toSide:'left',kind:'elbow',line:{fill:C.muted,width:2},tail:{type:'triangle'}});
 s.shapes.connect(dino,ad,{fromSide:'right',toSide:'top',kind:'elbow',line:{fill:C.muted,width:2},tail:{type:'triangle'}});
 s.shapes.connect(spm,ad,{fromSide:'right',toSide:'bottom',kind:'elbow',line:{fill:C.teal,width:2},tail:{type:'triangle'}});arrow(s,ad,out);
 text(s,'像素解码器：6 层多尺度融合',60,551,560,42,27);
 text(s,'统一投影至 256 通道',60,595,560,35,23,C.muted);
 text(s,'查询解码器：9 层，100 个查询',660,551,560,42,27);
 text(s,'每个查询预测类别与区域掩码',660,595,560,35,23,C.muted);
 text(s,'主干不更新；SPM、Adapter 和 Mask2Former 联合训练。',60,630,1100,35,23,C.teal,true);
}
// 7. feature fusion
{
 const s=slide('四层特征的选取与融合',7,'讲解约 80 秒。DINOv3 选取零起始索引 4、11、17、23 的中间输出。1024 输入、patch 16，所以四层都是 64×64、1024 通道。它们对应不同深度，不是四种原生分辨率。SPM 从原图产生 1/4、1/8、1/16、1/32 空间特征。Adapter 依次通过可变形注意力读取 DINO 语义，更新空间特征流，不把更新写回冻结主干。随后将每层 DINO 特征缩放到对应尺度，与空间特征相加并归一化。Mask2Former 再融合多尺度，生成类别和 mask。图中的加号为逐元素相加，未人为设置固定层级融合比例。\n来源：D:/aic/2026aic/v4_base/aic_dino_m2f/models/adapter.py，第 97–163 行；D:/aic/2026aic/v4_base/configs/baseline_v1.yaml。');
 text(s,'中间层索引',60,158,180,38,25,C.muted);
 const xs=[280,510,740,970];
 ['4','11','17','23'].forEach((v,i)=>{box(s,`索引 ${v}`,xs[i],151,190,62,'#E3E9EE',C.ink,28);text(s,'64 × 64',xs[i],224,190,35,24,C.muted,false,'center');});
 text(s,'索引从 0 开始，四层空间尺寸相同',280,270,900,40,26,C.ink,true);
 const fusion=box(s,'可训练 SPM ＋ Adapter：可变形注意力交互，更新空间特征',280,335,880,75,C.light,C.teal,27);
 text(s,'空间细节融合',60,350,190,40,25,C.muted);
 ['256 × 256','128 × 128','64 × 64','32 × 32'].forEach((v,i)=>{const n=box(s,v,xs[i],478,190,62,C.white,C.ink,26);text(s,['1/4','1/8','1/16','1/32'][i],xs[i],550,190,34,24,C.muted,false,'center');s.shapes.add({geometry:'connector',kind:'straight',position:{left:xs[i]+95,top:413,width:0,height:58},line:{fill:C.teal,width:2},tail:{type:'triangle'}});});
 text(s,'四尺度输出',60,490,190,40,25,C.muted);
 text(s,'空间特征 ＋ 对应 DINO 特征缩放结果，归一化后送入 Mask2Former',60,620,1160,42,25,C.teal,true);
}
// 8. training
{
 const s=slide('训练配置与针对性调整',8,'讲解约 70 秒。主干保持冻结，使用 AdamW 训练适配模块与分割头。学习率为 1e-4，weight decay 为 0.05，预热三个 epoch，随后采用 Polynomial 衰减，并使用 BF16。原始基线物理 batch 为 2、有效 batch 为 8，V4 配置物理 batch 为 4、有效 batch 为 8。分类 CE、掩码 BCE 和 Dice 的主损失系数分别为 2、5、5，同时使用辅助层监督。针对裸地，将分类损失中的类别权重提高到 1.5，并配合加权采样和针对性裁剪。小、中面积裸地区域使用 512 或 768 裁剪后恢复输入尺寸。多个策略在一个改进版本中联合使用，结果只能归因于组合改动。\n来源：D:/aic/useless/dinov3_m2f_baseline_v1_staging/configs/baseline_v1.yaml；D:/aic/2026aic/v4_base/configs/baseline_v1.yaml；D:/aic/2026aic/v4_base/aic_dino_m2f/losses/criterion.py。配置是代码版本记录，具体成绩以用户提供结果为准。');
 text(s,'优化与训练',60,151,520,48,32,C.ink,true);
 text(s,'AdamW，学习率 1×10⁻⁴\nWeight decay 0.05\nWarmup 3 轮，Polynomial 衰减\nBF16，有效 batch 8',60,221,545,210,28);
 text(s,'训练上限由 150 轮调整为 50 轮\n早停耐心由 20 轮调整为 8 轮',60,381,550,75,23,C.muted);
 text(s,'裸地专项调整',690,151,530,48,32,C.ink,true);
 text(s,'分类损失中的裸地权重 1.5\n其余有效类别权重 1.0\n加权采样，提高裸地出现频率\n针对性裁剪，保留小区域监督',690,221,530,210,28);
 line(s,60,475,1160);
 text(s,'损失函数',60,520,230,50,31,C.ink,true);
 text(s,'2 × 分类 CE ＋ 5 × 掩码 BCE ＋ 5 × Dice',330,520,890,50,29,C.teal,true);
 text(s,'另含辅助层监督；裸地权重属于分类损失，不是特征融合系数。',330,585,890,65,23,C.muted);
}
// 9. trainadd
{
 const s=slide('trainadd：加入退化训练样本',9,'讲解约 65 秒。观察到测试集中部分图像模糊、低对比度或偏暗后，从训练集选择相似场景，构建画质退化版本。图中展示已有素材中的原图和退化图，空间位置不变，因此可以复用原始像素标签。训练时混合原始与退化样本，保留干净样本的监督，也覆盖低画质场景。已有处理清单共 1,027 张，包括 650 张农田场景与 377 张裸地场景；V4 实际训练配置为 1,024 张，应以每次使用的清单为准。这里不把两种计数混为一谈。下一步可以单独研究退化强度、采样比例和样本损失权重。\n图片来源：D:/aic/useless/dataset/train/train/images/0557.png；D:/aic/useless/dataset/scene_processed_all_v1/images/agricultural_0557_heavy.png。数据处理说明：D:/aic/useless/dataset/scene_processed_all_v1/manifest.csv、summary.json；D:/aic/useless/baseline/TRAINADD.md；D:/aic/2026aic/v4_base/configs/baseline_v1.yaml。');
 await photo(s,`${data}/train/train/images/0557.png`,60,170,340,340);
 await photo(s,`${data}/scene_processed_all_v1/images/agricultural_0557_heavy.png`,440,170,340,340);
 text(s,'原始训练图像',60,525,340,42,28,C.ink,true);text(s,'已有 trainadd 退化图像',440,525,350,42,28,C.ink,true);
 text(s,'处理不改变空间位置，两者复用原始标签',60,592,720,60,25,C.teal,true);
 text(s,'训练动机',835,170,365,45,31,C.ink,true);text(s,'覆盖测试中出现的\n模糊、偏暗等低画质情况',835,228,365,100,27);
 text(s,'接入方式',835,370,365,45,31,C.ink,true);text(s,'原始样本与退化样本\n混合训练\n\n保留原图像素标签',835,427,365,165,27);
}
// 10. results
{
 const s=slide('实验结果与最终方案',10,'讲解约 50 秒。以本次用户确认的结果为准：YOLO 本地 80.13%、线上 66.35%；DINOv3 基线本地 79.80%、线上 68.10%；改进版本地 80.00%、线上 68.45%；最终 trainadd 版本地 81.30%、线上 69.03%。线上绝对成绩显示最终版本最好。按当前记录计算，最终较 YOLO 高 2.68 个百分点，较 DINOv3 基线高 0.93 个百分点，trainadd 相对改进版增加 0.58 个百分点。增幅的严格解释需要同一线上测试集。早期 Fold0 为 1,399 张，后续 clean 验证集为 1,368 张，本地数值不能当成严格统一划分下的消融。\n来源：用户在本对话提供并确认的成绩表，2026-10-22。线上测试子集尚未注明。');
 table(s,[['实验版本','本地 mIoU','线上 mIoU'],['YOLO 基线','80.13%','66.35%'],['DINOv3 基线','79.80%','68.10%'],['DINOv3 改进版','80.00%','68.45%'],['DINOv3＋trainadd','81.30%','69.03%']],60,177,720,350,[340,190,190],25);
 text(s,'最终方案',845,178,365,44,28,C.muted);text(s,'69.03%',835,250,385,100,68,C.teal,true);text(s,'线上 mIoU',845,365,355,45,29);
 text(s,'DINOv3＋trainadd',845,452,355,54,30,C.ink,true);
 text(s,'各版本本地验证划分存在差异；线上成绩按实验记录汇总。',60,582,1160,70,22,C.muted);
}
// 11. conclusion
{
 const s=slide('总结与下一步',11,'讲解约 25 秒。本次最终方案是冻结 DINOv3 主干、训练 Adapter 与 Mask2Former，并加入 trainadd 退化样本，记录的线上 mIoU 为 69.03%。主要工作包括把预训练表征适配到八类航拍分割、针对裸地监督不足进行调整，以及针对低画质问题补充训练样本。下一步应统一评估划分，研究退化样本强度、占比和权重，并拆开验证损失、采样和增强的贡献。\n来源：本对话确认的最终方案与成绩。后续方向属于建议，未声称已经完成。');
 text(s,'最终采用 DINOv3＋trainadd',60,155,1160,70,43,C.teal,true);
 text(s,'冻结主干保留预训练表征\n训练 Adapter 与 Mask2Former 完成任务适配\n加入退化样本，覆盖低画质场景',60,263,1150,170,31);
 line(s,60,478,1160);
 text(s,'下一步',60,530,240,50,31,C.ink,true);
 text(s,'统一验证划分，拆分策略做消融\n调整退化强度、样本比例与损失权重',360,526,840,100,29);
}

const proto=p.toProto();await fs.writeFile(path.join(build,'deck.json'),JSON.stringify(proto));
const draft=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(draft);
console.log('EXPORTED',draft);
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.items[i];const stem=`slide-${String(i+1).padStart(2,'0')}`;
 const png=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,'previews',stem+'.png'),new Uint8Array(await png.arrayBuffer()));
 const lay=await s.export({format:'layout'});await fs.writeFile(path.join(build,'previews',stem+'.json'),await lay.text());
 console.log('RENDERED',i+1);
}
const finalPath=path.join(workspace,'output','航拍语义分割_DINOv3方案汇报.pptx');
const result=await finalizePresentation({workspaceDir:workspace,candidatePath:draft,finalPath,pythonExecutable:py,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','10'],explicitTotalSlideCount:11,requiredNativeTableOwnerSlides:[10],requiredNativeChartOwnerSlides:[4],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[F]},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
console.log('FINAL',JSON.stringify(result));
