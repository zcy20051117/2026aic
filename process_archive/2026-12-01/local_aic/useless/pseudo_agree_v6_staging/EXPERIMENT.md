# LoveDA + Vehicle AIC V5

This run initializes the trainable adapter and Mask2Former parameters from the
clean-hard V4 `best.pth`. The DINOv3 backbone remains frozen. Optimizer,
scheduler, epoch count, early stopping, and output files start as a new run.

Training consists of all 2,522 LoveDA Train pairs and the 2,500 original AIC
training pairs with the largest Vehicle pixel fraction. A seeded hash breaks
ties. Original AIC validation (1,368 pairs) is used unchanged. `trainadd` is
not included. The three generated manifests and `selection_summary.json` are
kept in `manifests/`. LoveDA official label 6 (Forest) uses the existing AIC
Vegetation label; labels 1-7 map directly and 0 is ignored. LoveDA supplies no
Vehicle labels, so the 2,500 AIC pairs retain that supervision.

The architecture, Barren class weight 1.5, Barren augmentation and weighted
sampling, batch size 3 with an optimizer update on each batch, learning rate,
and original 50-epoch LR schedule match V4. This pilot stops after epoch 10,
or after four consecutive epochs without validation mIoU improvement.
Batch 3 completed a mixed-source optimizer-step smoke test at 25.46 GiB peak
allocated GPU memory. Batch 4 ran out of GPU memory during the forward pass,
including with expandable CUDA allocation. No batch-value whitelist is used.
Validation runs each epoch and reports `train_loss_total`, `val_loss_total`,
mIoU, and per-class IoU/precision/recall in `epoch_metrics.csv`. The starting
checkpoint is validated and saved as epoch 0 in the new output directory.

On the server:

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/loveda_vehicle_mix_v5
bash scripts/launch_formal.sh
tmux attach -t aic_dino_m2f_loveda_vehicle_mix_v5
```

The launch script prepares manifests if needed and then starts training in a
tmux session. It refuses an existing populated output directory. The V4
checkpoint and output directory are not modified.

## Continuation after early stop

`scripts/launch_resume15.sh` prepares a separate output directory using the
epoch 6 V5 `last.pth`, including optimizer, scheduler, and RNG state. It copies
the existing best checkpoints and metrics, resets the consecutive non-improvement
counter, changes patience from 4 to 10, and resumes at epoch 7. The end epoch
is 21, so this stage runs at most 15 more epochs. The original V5 output,
including the test2 ZIP, is unchanged.
