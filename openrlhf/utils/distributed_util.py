def torch_dist_barrier_and_cuda_sync():
    """Synchronize distributed training and active accelerator operations.

    This function ensures that:
    1. All distributed processes reach this point (barrier)
    2. All operations on the active accelerator (CUDA, NPU, XPU, etc.) are completed
    """
    import torch

    torch.distributed.barrier()
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()
