import datetime
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist

rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=60))
value = torch.tensor([rank + 1.0],device=f'cuda:{rank}')
dist.all_reduce(value)
assert value.item() == 36.0, (rank,value.item())
dist.barrier()
if dist.get_rank() == 0:
    result={'status':'passed','backend':'nccl','world_size':dist.get_world_size(),'all_reduce_sum':value.item(),'is_training':False}
    (Path(__file__).resolve().parent/'comm_check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
dist.destroy_process_group()
