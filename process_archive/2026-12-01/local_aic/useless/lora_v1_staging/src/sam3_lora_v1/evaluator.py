"""AIC 8-class metrics; GT zero is ignored."""
import torch
import torch.nn.functional as F
def scores_to_official_ids(scores, original_size):
 return F.interpolate(scores[None].float(),size=original_size,mode='bilinear',align_corners=False)[0].argmax(0).to(torch.uint8)+1
class AICMetricsAccumulator:
 def __init__(self):self.confusion=torch.zeros((8,8),dtype=torch.int64)
 def update(self,prediction,ground_truth):
  valid=ground_truth.ne(0); truth=ground_truth[valid].long()-1;pred=prediction[valid].long()-1
  self.confusion+=torch.bincount(truth*8+pred,minlength=64).reshape(8,8)
 def summary(self):
  c=self.confusion;tp=c.diag().float();den=c.sum(0).float()+c.sum(1).float()-tp;iou=torch.where(den>0,tp/den,torch.nan);n=int(c.sum())
  return {'miou':float(torch.nanmean(iou)),'pixel_accuracy':float(tp.sum()/n) if n else float('nan'),'evaluated_pixels':n}
