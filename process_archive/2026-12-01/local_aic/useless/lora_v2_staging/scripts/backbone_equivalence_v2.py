"""Eight-image end-to-end equivalence for frozen no-grad SAM3 backbone V2."""
import csv,json,os,types
from datetime import UTC,datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3_lora_v2.frozen_backbone import lock_vision_backbone_eval
from sam3_lora_v2.injection import freeze_base_parameters,inject_seven_module_lora
from sam3_lora_v2.nested import detach_nested
from sam3_lora_v2.official_adapter import collate_aic_semantic_samples,move_aic_batch_to_device
ROOT=Path('/root/autodl-tmp/aic');OUT=ROOT/'code2/lora_v2/outputs/sam3_lora_v2/preflight';CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt';MAP=OUT/'non_backbone_module_map.csv'
def sample(name):
 im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
 gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True));return im,gt,name
def model(device):return build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device=device,eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False)
def install_no_grad_trunk(m):
 trunk=lock_vision_backbone_eval(m);original=trunk.forward
 def forward(_self,*args,**kwargs):
  with torch.no_grad():return detach_nested(original(*args,**kwargs))
 trunk.forward=types.MethodType(forward,trunk);return trunk
def main():
 OUT.mkdir(parents=True,exist_ok=True);status=OUT/'backbone_equivalence_status.json';status.write_text(json.dumps({'phase':'starting'},indent=2),encoding='utf8');os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
 device='cuda' if torch.cuda.is_available() else 'cpu';names=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()][:8]
 if len(names)!=8:raise RuntimeError('need eight fixed training samples')
 base=model(device).eval();candidate=model(device);rows=list(csv.DictReader(MAP.open()));inject_seven_module_lora(candidate,rows);freeze_base_parameters(candidate);candidate.eval();trunk=install_no_grad_trunk(candidate)
 report={'phase':'complete','device':device,'images':[],'backbone_eval_locked':not trunk.training,'backbone_no_grad':True,'backbone_detached':True,'argmax_agreement':1.0}
 for name in names:
  batch=move_aic_batch_to_device(collate_aic_semantic_samples([sample(name)]),device)
  with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
   left=base(batch['aic'])[0]['semantic_seg'];right=candidate(batch['aic'])[0]['semantic_seg']
  delta=(left.float()-right.float()).abs();same=bool(torch.equal(left.argmax(0),right.argmax(0)));report['images'].append({'image':name,'score_shape':list(left.shape),'dtype':str(left.dtype),'max_abs_diff':float(delta.max()),'mean_abs_diff':float(delta.mean()),'argmax_agreement':same});report['argmax_agreement']*=float(same)
 report['gate_passed']=bool(report['argmax_agreement']==1.0 and all(x['max_abs_diff']<=1e-4 for x in report['images']));report['finished_at_utc']=datetime.now(UTC).isoformat();(OUT/'output_equivalence.json').write_text(json.dumps(report,indent=2),encoding='utf8');(OUT/'backbone_freeze_report.md').write_text('# Backbone Freeze Report\n\n```json\n'+json.dumps(report,indent=2)+'\n```\n',encoding='utf8');status.write_text(json.dumps(report,indent=2),encoding='utf8')
 if not report['gate_passed']:raise RuntimeError('frozen-backbone/no-grad output equivalence failed')
if __name__=='__main__':main()
