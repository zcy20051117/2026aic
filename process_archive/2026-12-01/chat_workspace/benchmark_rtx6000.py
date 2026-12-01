"""Target-only capacity and throughput probe; never writes formal training weights."""
import argparse,gc,json,time
from pathlib import Path
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);p.add_argument('--checkpointing',type=int,required=True);a=p.parse_args()
    c=load_config();t=c['training'];t['batch_size']=a.batch;t['gradient_accumulation_steps']=8//a.batch;t['gradient_checkpointing']=bool(a.checkpointing);t['num_workers']=8
    assert a.batch*t['gradient_accumulation_steps']==8
    torch.set_num_threads(8);seed_all(42);device=torch.device('cuda')
    result={'batch_size':a.batch,'gradient_accumulation_steps':8//a.batch,'gradient_checkpointing':bool(a.checkpointing),'effective_batch_size':8}
    label=f"batch{a.batch}_cp{a.checkpointing}"
    try:
        model,loaded=build(c);model.to(device).train()
        criterion=build_criterion(c,records(c,names())).to(device);opt,sch,scaler=setup_optim(c,model,450)
        data=iter(loader(c,names()[:24],True,1));times=[];first=True
        torch.cuda.reset_peak_memory_stats()
        for window in range(3):
            torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
            for j in range(t['gradient_accumulation_steps']):
                b=next(data);images=b['image'].to(device);truth=b['semantic'].to(device)
                with amp(c,device):out=model(images)
                losses=criterion(out,targets_from_semantic(truth),b['source'],training=True)
                loss=losses['loss_total'];assert torch.isfinite(loss)
                (loss/t['gradient_accumulation_steps']).backward()
                if first:
                    grads=[x.grad for x in model.dino_adapter.backbone.blocks[0].parameters() if x.grad is not None]
                    assert grads and any(x.detach().float().norm()>0 for x in grads);first=False
                del out,losses,loss,images,truth
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();sch.step()
            torch.cuda.synchronize();times.append(time.perf_counter()-start)
        result.update(passed=True,optimizer_steps=3,images=24,window_seconds=times,steady_images_per_second=16/sum(times[1:]),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            parameters=loaded['trainable_parameters'],gpu=torch.cuda.get_device_name())
        # Eval-mode postprocess on a real mini-batch, with no gradients.
        model.eval()
        with torch.inference_mode(),amp(c,device):
            b=next(iter(loader(c,names()[:2])));out=model(b['image'].to(device))
            score=semantic_scores(out['pred_logits'],out['pred_masks'],output_size=(1024,1024),query_chunk=20)
            assert score.shape[1:]==(8,1024,1024)
        result['eval_inference_passed']=True
    except torch.OutOfMemoryError as error:
        result.update(passed=False,error='CUDA OOM',detail=str(error)[:300])
    write_json(ROOT/f'migration/benchmark_{label}.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
