"""2枚のGPUの間で、結果の交換(all-reduce)に1回どれくらいかかるか。torchrun --nproc-per-node 2 nccl_lat.py"""
import os, time, torch, torch.distributed as d
d.init_process_group("nccl"); r = d.get_rank(); torch.cuda.set_device(r)
for kb in (6, 8, 64, 1024, 16384):
    x = torch.ones(kb * 512, dtype=torch.bfloat16, device="cuda"); n = 2000 if kb <= 64 else 200
    for _ in range(50): d.all_reduce(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): d.all_reduce(x)
    torch.cuda.synchronize(); e = (time.perf_counter() - t) / n
    if r == 0: print(f"{kb:6d} KB  {e*1e6:8.1f} us/回  {kb*1024/e/1e9:6.1f} GB/s", flush=True)
d.destroy_process_group()
