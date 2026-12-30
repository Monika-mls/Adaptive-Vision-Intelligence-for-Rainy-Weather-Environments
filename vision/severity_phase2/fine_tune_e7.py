"""E7-A: fine-tune more MobileNetV3-Small blocks from verified E3 weights.

Independent experiment. Does not modify the production checkpoint or routing.
"""
import argparse
from datetime import datetime
from pathlib import Path


def selection_key(metrics):
    # Accuracy is primary for the requested target; macro F1 breaks ties.
    return (metrics["accuracy"], metrics["macro_f1"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute-training", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--last-blocks", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--classifier-lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=100)
    a = p.parse_args()
    if min(a.last_blocks, a.epochs, a.batch_size, a.patience, a.log_every) < 1:
        p.error("Positive block, epoch, batch, patience, and log values required")
    if not 0 <= a.seed < 2**32-a.epochs:
        p.error("Invalid seed")

    import torch
    from vision.severity_phase2.cache_finetuned_features import (
        load_finetuned_model, SOURCE, EXPECTED_SOURCE_HASH)
    from vision.severity_phase2.dataset import (
        CLASS_NAMES, CLASS_TO_INDEX, DEFAULT_MANIFEST,
        create_four_class_dataloader)
    from vision.severity_phase2.model import sha256_file, parameter_summary
    from vision.severity_phase2.fine_tune import (
        configure_fine_tuning, create_optimizer, run_epoch, run_preflight,
        snapshot_protected_state, verify_protected_state,
        snapshot_trainable_backbone, backbone_has_changed)
    from vision.severity_phase2.train import set_seed, atomic_save_checkpoint, write_json

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_seed(a.seed)
    # Match the deployed E3 single-image validation settings.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    model, source = load_finetuned_model(device)
    indices = configure_fine_tuning(model, a.last_blocks)
    opt = create_optimizer(model, a.backbone_lr, a.classifier_lr)
    train = create_four_class_dataloader(split="train", batch_size=a.batch_size,
                                         shuffle=True, seed=a.seed)
    val = create_four_class_dataloader(split="validation", batch_size=1,
                                       shuffle=False, seed=a.seed)
    if (len(train.dataset), len(val.dataset)) != (3100, 440):
        raise RuntimeError("Unexpected finalized dataset size")
    print("E7-A | verified E3 checkpoint:", SOURCE)
    print("Unfrozen block indices:", indices)
    print("Train / validation:", len(train.dataset), len(val.dataset))
    print("Train batch:", a.batch_size, "| Validation batch: 1")
    print("Parameter summary:", parameter_summary(model), flush=True)
    if a.preflight:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        run_preflight(model, train, opt, device)
        print("[PASS] E7-A preflight; no permanent weights written.")
        return

    config = {
        **vars(a), "experiment": "E7-A", "unfrozen_block_indices": indices,
        "validation_batch_size": 1, "batchnorm_frozen": True,
        "parent_checkpoint_sha256": EXPECTED_SOURCE_HASH,
        "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
        "torch_version": str(torch.__version__),
        "matmul_precision": "highest", "matmul_allow_tf32": False,
        "cudnn_allow_tf32": True,
    }
    protected = snapshot_protected_state(model)
    starting = snapshot_trainable_backbone(model)
    out = Path("checkpoints/severity_phase2/e7_progressive") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", out, flush=True)
    write_json(out/"config.json", config)

    def save_best(epoch, metrics):
        atomic_save_checkpoint(out/"best.pt", {
            "epoch": epoch,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "architecture": "mobilenet_v3_small", "preprocessing": "IMAGENET1K_V1",
            "classes": list(CLASS_NAMES), "class_to_index": CLASS_TO_INDEX,
            # Deliberately distinct so the E3 deployment loader cannot accept it.
            "experiment_type": "phase2_e7_progressive_candidate",
            "backbone_frozen": False, "manifest_sha256": config["manifest_sha256"],
            "source_checkpoint_sha256": source["source_checkpoint_sha256"],
            "parent_checkpoint_sha256": EXPECTED_SOURCE_HASH,
            "best_macro_f1": metrics["macro_f1"], "validation_metrics": metrics,
            "config": config,
        })

    baseline = run_epoch(model, val, device, epoch=0, log_every=a.log_every)
    write_json(out/"baseline.json", baseline)
    print(f"Baseline accuracy: {baseline['accuracy']:.2%} | Macro F1: {baseline['macro_f1']:.4f}", flush=True)
    if abs(baseline["accuracy"] - 268/440) > 0.02:
        raise RuntimeError("E3 baseline differs materially from saved deployment predictions. Check preprocessing / device before training.")
    best, best_epoch, stale, history = baseline, 0, 0, []
    save_best(0, baseline)
    stop_reason = "maximum_epochs"
    for epoch in range(1, a.epochs+1):
        set_seed(a.seed+epoch)
        train.generator.manual_seed(a.seed+epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"\nE7-A epoch {epoch}/{a.epochs}", flush=True)
        training = run_epoch(model, train, device, optimizer=opt, epoch=epoch, log_every=a.log_every)
        validation = run_epoch(model, val, device, epoch=epoch, log_every=a.log_every)
        verify_protected_state(model, protected)
        if not backbone_has_changed(model, starting):
            raise RuntimeError("Unfrozen feature blocks did not update")
        peak = torch.cuda.max_memory_allocated()/1024**2 if device.type == "cuda" else None
        improved = selection_key(validation) > selection_key(best)
        if improved:
            best, best_epoch, stale = validation, epoch, 0
            save_best(epoch, validation)
        else:
            stale += 1
        history.append({"epoch": epoch, "training": training, "validation": validation,
                        "best_epoch": best_epoch, "peak_gpu_allocated_mib": peak})
        write_json(out/"history.json", history)
        print(f"Accuracy: {validation['accuracy']:.2%} | Macro-F1: {validation['macro_f1']:.4f} | Best: {best['accuracy']:.2%} | Peak MiB: {peak}", flush=True)
        if stale >= a.patience:
            stop_reason = "early_stopping"
            break
    summary = {
        "status": "completed", "experiment": "E7-A", "best_epoch": best_epoch,
        "epochs_completed": len(history), "stop_reason": stop_reason,
        "baseline": baseline, "best_validation_metrics": best,
        "accuracy_improvement": best["accuracy"]-baseline["accuracy"],
        "target_75_percent_met_on_validation": best["accuracy"] >= .75,
        "independent_test_validated": False, "deployment_changed": False,
        "candidate_checkpoint": str(out/"best.pt"),
    }
    write_json(out/"training_summary.json", summary)
    print(f"Best epoch: {best_epoch} | Accuracy: {best['accuracy']:.2%} | Macro-F1: {best['macro_f1']:.4f}")
    print("Output:", out)
    print("Status: completed; candidate only, production unchanged")


if __name__ == "__main__":
    main()
