import html,json
from common import ROOT

def generate():
    history=json.loads((ROOT/'reports/history.json').read_text());final=json.loads((ROOT/'reports/final_full_training_metrics.json').read_text())
    best=json.loads((ROOT/'reports/best_selection.json').read_text())
    classes=final['per_class_iou_by_name'];weak=sorted((v,k) for k,v in classes.items() if v is not None)[:3]
    loss_start=history[0]['training']['loss_total'];loss_end=history[-1]['training']['loss_total']
    rows=''.join(f"<tr><td>{h['epoch']}</td><td>{h['training']['loss_total']:.6f}</td><td>{h['training']['seconds']:.1f}</td><td>{h['training']['peak_memory_gib']:.2f}</td><td>{h['validation']['sample_count'] if h['validation'] else '-'}</td><td>{h['validation']['miou'] if h['validation'] else '-'}</td></tr>" for h in history)
    def fmt(v):return '-' if v is None else f'{v:.6f}'
    cr=''.join(f"<tr><td>{k}</td><td>{fmt(v)}</td><td>{fmt(final['per_class_precision_by_name'][k])}</td><td>{fmt(final['per_class_recall_by_name'][k])}</td></tr>" for k,v in classes.items())
    comparisons=[]
    for e1,e2 in [(13,16),(19,20)]:
        a,b=history[e1-1]['validation'],history[e2-1]['validation']
        comparisons.append({'same_subset_epochs':[e1,e2],'sample_count':a['sample_count'],'delta_miou':b['miou']-a['miou'],
            'class_iou_changes':{k:(None if a['per_class_iou_by_name'][k] is None or b['per_class_iou_by_name'][k] is None else b['per_class_iou_by_name'][k]-a['per_class_iou_by_name'][k]) for k in classes}})
    from common import write_json
    write_json(ROOT/'reports/bottleneck_analysis.json',{'training_loss_first':loss_start,'training_loss_last':loss_end,'same_subset_comparisons':comparisons,'lowest_full_training_iou_classes':weak,
        'interpretation':'Metrics measure agreement with mixed/pseudo target masks. Different-size subsets cannot establish a clean temporal trend. Mask2Former point-sampled loss and lower-resolution masks may limit fitting isolated randomly substituted pixels; this is a hypothesis, not a measured causal attribution.'})
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Training Set Memorization v1</title><style>body{{font:16px system-ui;max-width:1100px;margin:40px auto}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:8px}}pre{{white-space:pre-wrap}}</style><h1>Training Set Memorization v1</h1><p>20 epochs completed; no further training is scheduled.</p><p>All 3594 original images are used for training. Augmentations, freezing, dropout, weight decay, label smoothing and EMA are disabled. Ignore ID 0 is excluded.</p><h2>Final full-training-set inference (3594 images)</h2><p>mIoU={final['miou']:.8f}; Pixel Accuracy={final['pixel_accuracy']:.8f}. Reloaded best.pth from epoch {best['epoch']}, selected using {best['sample_count']} training-subset images.</p><p>These metrics measure agreement with the supplied mixed/pseudo target masks, not generalization or independent ground truth.</p><h2>Loss and fitting bottlenecks</h2><p>Training loss: {loss_start:.6f} → {loss_end:.6f}. Lowest full-training IoUs: {html.escape(str(weak))}.</p><p>Only epochs 13→16 and 19→20 use identical subsets. Their class-wise changes are recorded below. Values from different subsets must not be interpreted as a full-training-set trend.</p><pre>{html.escape(json.dumps(comparisons,indent=2))}</pre><p>A plausible fitting limitation is the mismatch between isolated, randomly replaced target pixels and the model's lower-resolution mask representation and sampled mask loss. This experiment does not isolate causality, and no automatic strategy changes were made.</p><h2>Epoch records</h2><table><tr><th>Epoch</th><th>Loss</th><th>Train seconds</th><th>Peak GiB</th><th>Subset size</th><th>Subset mIoU</th></tr>{rows}</table><h2>Full-training class metrics</h2><table><tr><th>Class</th><th>IoU</th><th>Precision</th><th>Recall</th></tr>{cr}</table><p>Exact 1024×1024 masks and RGB/Target/Prediction/Error panels are in ../final_inference/. Confusion matrix rows are targets and columns are predictions.</p></html>'''
    (ROOT/'reports/experiment_report.html').write_text(page)

if __name__=='__main__':generate()
