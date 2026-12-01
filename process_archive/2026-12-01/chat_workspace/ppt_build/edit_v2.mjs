import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
process.env.RUNTIME_NODE_MODULES='C:/Users/张晨昱/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const work=path.resolve(import.meta.dirname,'..');
const src=path.join(work,'output','航拍语义分割_DINOv3方案汇报.pptx');
const stage=path.join(import.meta.dirname,'revision2');await fs.mkdir(stage,{recursive:true});
await fs.mkdir(path.join(stage,'final'),{recursive:true});
const skill='C:/Users/张晨昱/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11348/skills/presentations';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const p=await PresentationFile.importPptx(await FileBlob.load(src));
const F='Microsoft YaHei';const C={ink:'#142C42',muted:'#536778',teal:'#087F83',light:'#EAF3F5',gray:'#DDE5EB',bg:'#F8FAFC',white:'#FFFFFF'};
let seq=1000;
function text(s,t,x,y,w,h,size=24,color=C.ink,bold=false){const q=s.shapes.add({name:`revision-text-${++seq}`,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=t;q.text.style={typeface:F,fontSize:size,color,bold,verticalAlignment:'top',autoFit:'none',insets:0};return q;}
function box(s,t,x,y,w,h,fill=C.light,size=23,color=C.ink){const q=s.shapes.add({name:`revision-node-${++seq}`,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:C.gray,width:1}});q.text=t;q.text.style={typeface:F,fontSize:size,color,bold:true,alignment:'center',verticalAlignment:'middle',insets:8,autoFit:'none'};return q;}
function connect(s,a,b,from='bottom',to='top',kind='straight'){return s.shapes.connect(a,b,{kind,fromSide:from,toSide:to,line:{fill:C.muted,width:1.6},tail:{type:'triangle',width:'sm',length:'sm'}});}
function segment(s,x,y,w,h,tip=false){s.shapes.add({geometry:'connector',kind:'straight',position:{left:x,top:y,width:w,height:h},line:{fill:C.muted,width:1.6},...(tip?{tail:{type:'triangle',width:'sm',length:'sm'}}:{})});}
function reset(s,title,page){s.shapes.deleteAll();text(s,title,60,42,1160,65,43,C.ink,true);text(s,String(page).padStart(2,'0'),1170,668,50,28,18,C.muted);}
// Replace only the two requested slides, preserving the imported deck.
{
 const s=p.resolve('sl/hwbqtkby');reset(s,'赛题背景、数据与参赛要求',2);
 text(s,'面向精准农业、城市测绘与应急安防，对复杂航拍场景中的地物进行逐像素分类。',60,125,1160,65,26);
 text(s,'数据来源与任务',60,207,530,44,30,C.teal,true);
 text(s,'公开无人机／遥感数据＋南航实验室自采数据\n训练集 6,996 张，统一切分为 1024 × 1024\n8 个有效类别，另设忽略类',60,264,550,122,24);
 text(s,'背景、建筑、道路、水体\n裸地、植被、农田、车辆',60,386,545,78,25,C.ink,true);
 text(s,'测试数据分阶段发布',680,207,540,44,30,C.teal,true);
 const values=[['阶段','图像数','评测数据'],['初赛','500','Test1'],['复赛','1,300','Test2'],['半决赛','3,594','Test1＋2＋3']];
 const tb=s.tables.add({rows:4,columns:3,left:680,top:264,width:540,height:176,columnWidths:[125,130,285],values});tb.borders.assign({fill:C.gray,width:1});
 for(let r=0;r<4;r++)for(let c=0;c<3;c++){let cell=tb.getCell(r,c);cell.fill=r===0?C.ink:C.white;cell.text.style={typeface:F,fontSize:23,color:r===0?C.white:C.ink,bold:r===0,verticalAlignment:'middle',insets:8};}
 text(s,'Test3 新增 1,794 张；各阶段存在类别与场景分布差异。',680,451,540,58,21,C.muted);
 text(s,'评价与约束',60,505,545,44,30,C.teal,true);
 text(s,'mIoU：8 个有效类别 IoU 的平均值\n使用官方数据与公开预训练权重\n单模型提交，不使用额外数据或多模型集成',60,558,565,97,23);
 text(s,'提交要求',680,516,540,44,30,C.teal,true);
 text(s,'同名、同尺寸的单通道 PNG，按类别 ID 编码\n复赛起提交预测 ZIP、可复现 Docker\n以及技术方案 PDF',680,569,540,93,23);
 s.speakerNotes.text='讲解约 60 秒。赛题服务于精准农业、城市测绘、应急安防和环境监测。数据来自公开无人机与部分遥感数据，以及南京航空航天大学工信部重点实验室自采数据，已经统一清洗、类别映射并切为 1024×1024 图块。任务是输出每个像素的类别，类别总数为九个，含背景及忽略类，忽略类不参与 mIoU，所以有效评价类别为八个。PDF 使用森林的名称，项目代码将其称为 Vegetation，这里沿用项目中的植被；荒地在项目中称裸地。训练集 6,996 张，Test1 为 500 张，Test2 为 1,300 张，Test3 新增 1,794 张，半决赛合并三部分共 3,594 张。初赛、复赛成绩不计入决赛总分，半决赛计入。测试集的类别比例与场景分布会变化，需要关注泛化。指标是八类 IoU 的平均值，每类 IoU=TP/(TP+FP+FN)。允许公开学术预训练权重微调，不允许商业闭源模型 API、额外数据或多模型集成。预测必须为与原图同名同尺寸的单通道 PNG，像素 ID 为 0–8，不可用 RGB 或 Palette 图代替。复赛、半决赛还要求训练验证代码、环境、复现脚本的 Docker 与技术方案 PDF。\n来源：D:/aic/无人机低空航拍图像语义分割-2.pdf，第 1–5 页。半决赛 3,594=500+1,300+1,794。规则按该 PDF 版本表述。';
}
{
 const s=p.resolve('sl/x8f69ofe');reset(s,'DINOv3 与 Mask2Former 的具体结构',6);
 text(s,'DINOv3 ViT-L/16（冻结）',60,126,480,42,29,C.ink,true);
 text(s,'Mask2Former（参与训练）',590,126,630,42,29,C.teal,true);
 text(s,'输入图像 1024 × 1024，patch 为 16 × 16',60,177,475,36,23);
 const patch=box(s,'Patch Embedding\n4096 个 patch token，特征维度 1024\n加入 1 个 CLS、4 个寄存器 token',60,220,470,110,'#E3E9EE',23);
 const block=box(s,'24 × Transformer Block\nLN ＋ 16 头自注意力（RoPE）＋残差\nLN ＋ MLP（隐藏维度 4096）＋残差',60,365,470,125,'#E3E9EE',23);
 connect(s,patch,block);
 // Clear space beneath the arrow for the token description.
 const feature=box(s,'归一化后抽取索引 [4, 11, 17, 23]\n四份 64 × 64 × 1024 特征',60,525,470,78,'#E3E9EE',23);connect(s,block,feature);
 text(s,'SPM＋Adapter 融合为四尺度特征\n1/4、1/8、1/16、1/32（详见下一页）',60,619,485,65,23,C.teal,true);
 text(s,'Adapter 输出的四尺度特征',590,177,630,36,23);
 const pixel=box(s,'像素解码器：6 层多尺度可变形注意力\n1/8、1/16、1/32 投影至 256 维，8 个头',590,220,630,82,C.light,23,C.teal);
 text(s,'三尺度 memory',590,318,330,33,23,C.muted);
 text(s,'融合 1/4 分支',1000,318,220,33,23,C.muted);
 const decoder=box(s,'100 个查询，9 层 Decoder\n8 头 Masked Cross-Attention\nSelf-Attention ＋ FFN',590,371,380,112,C.light,23,C.teal);
 const masks=box(s,'1/4 像素特征\nmask_features\n256 维',1000,371,220,112,C.light,23,C.teal);
 connect(s,pixel,decoder,'bottom','top','elbow');connect(s,pixel,masks,'right','top','elbow');
 const cls=box(s,'类别线性头\n100 × (8＋no-object)',590,529,270,70,C.white,23);
 const mhead=box(s,'3 层 MLP 与像素特征点积\n生成 100 个区域掩码',900,529,320,70,C.white,23);
 connect(s,decoder,cls,'bottom','top','elbow');
 segment(s,920,483,0,31);segment(s,920,514,70,0);segment(s,990,514,0,15,true);
 segment(s,1110,483,0,46,true);
 text(s,'掩码上采样，类别概率与掩码概率相乘\n跨查询求和，再逐像素 argmax 得到八类结果',590,619,630,65,23,C.teal,true);
 s.speakerNotes.text='讲解约 100 秒。左侧是当前使用的 DINOv3 ViT-L/16，而不是通用的 DINOv3 所有规格。图像 1024×1024，16×16 的 patch 划分形成 64×64 网格，也就是 4096 个 patch token，每个 token 为 1024 维。再加入一个 CLS 和四个寄存器 token。主干有 24 个 Transformer Block，每个 block 先做 LayerNorm 和 16 头自注意力，注意力使用二维 RoPE 位置编码，再残差连接；之后做 LayerNorm 和 MLP，MLP 隐藏维度 4096，再残差连接。两个残差分支实际还含 LayerScale，图中为简化未展开。主干完全冻结，在 no_grad 下提取索引 4、11、17、23 的归一化 patch 特征。索引从零开始，相当于第 5、12、18、24 个 block 输出，每份特征均为 64×64×1024。它们经过下一页所示的 SPM 与 Adapter 适配为四尺度特征。\n右侧是本项目的 Mask2Former。1/8、1/16、1/32 三尺度先用 1×1 卷积投影到 256 维，位置编码后经过 6 层多尺度可变形注意力编码器，注意力为 8 头，FFN 隐藏维度 1024。像素解码器再将 1/8 输出上采样，与 1/4 侧分支相加，经卷积形成 1/4、256 维 mask_features。三尺度 memory 供查询解码器循环读取。100 个可学习查询经过 9 层解码，顺序为 masked cross-attention、自注意力、FFN；注意力为 8 头，查询维度 256，FFN 为 2048。前一轮预测 mask 限制下一轮 cross-attention 的区域。最终查询分为两个头：线性类别头输出 8 类加 no-object，共 9 个分数；3 层 MLP 将查询变为 mask embedding，与像素特征点积生成每个查询的区域 mask。语义后处理将 mask logits 上采样回 1024×1024 并 sigmoid，类别 logits softmax 后去除 no-object，将类别概率乘 mask 概率并跨 100 个查询求和，逐像素 argmax 得到八类语义标签。\n来源：D:/aic/useless/dinov3-main/dinov3/hub/backbones.py（dinov3_vitl16）；D:/aic/useless/dinov3-main/dinov3/layers/block.py；D:/aic/useless/dinov3-main/dinov3/models/vision_transformer.py；D:/aic/2026aic/v4_base/aic_dino_m2f/models/adapter.py、pixel_decoder.py、mask2former.py、postprocess.py；D:/aic/useless/dinov3-main/dinov3/eval/segmentation/models/heads/mask2former_transformer_decoder.py。';
}
await fs.writeFile(path.join(stage,'deck.json'),JSON.stringify(p.toProto()));
const candidate=path.join(stage,'candidate.pptx');await (await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++){const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(stage,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));}
const py='C:/Users/张晨昱/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const preserved=path.join(stage,'preserved.pptx');
execFileSync(py,[path.join(import.meta.dirname,'preserve_unchanged.py'),src,candidate,preserved],{stdio:'inherit'});
const result=await finalizePresentation({workspaceDir:work,candidatePath:preserved,finalPath:path.join(stage,'final','validated.pptx'),pythonExecutable:py,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--require-native-table-slide','2','--require-native-table-slide','10'],explicitTotalSlideCount:11,requiredNativeTableOwnerSlides:[2,10],requiredNativeChartOwnerSlides:[4],fontPolicy:{basis:'design',families:[F]},verifyArtifactToolImport:true,receiptPath:path.join(stage,'validation.json')});
console.log('VALIDATED',result.finalPath);
