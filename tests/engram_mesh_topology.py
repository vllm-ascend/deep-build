"""Exercise DeepEP topology discovery on A5 using synthetic JSON and a real process group.

Run with torchrun --standalone --nproc-per-node=8 tests/engram_mesh_topology.py.
No buffer or HCCL channel is created from the synthetic reports.
"""

import json
import os
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_ep


def probe(group, levels):
    loads = json.loads

    def substitute(data, *args, **kwargs):
        report = loads(data, *args, **kwargs)
        if isinstance(report, dict) and "rank_list" in report:
            return {"rank_list": [{"level_list": levels}]}
        return report

    with patch.object(json, "loads", substitute):
        return deep_ep.get_physical_domain_size(group)


def check(group):
    world, rank = group.size(), group.rank()
    assert world >= 2 and world % 2 == 0
    endpoint = {"addr_type": "EID", "addr": f"{rank + 1:032x}", "plane_id": "p0"}
    mesh = {"net_layer": "0", "net_instance_id": "local", "rank_addr_list": [endpoint]}
    clos = dict(mesh, net_layer=1, net_type="CLOS")
    invalid = [dict(endpoint, addr="0" * 32)]

    # Failed discoveries must not populate the cache or strand the other ranks.
    for levels, expected in (
        ([dict(mesh, rank_addr_list=invalid)] if rank == 0 else [mesh], "layer 0 has no valid EID"),
        ([mesh, dict(clos, rank_addr_list=[])], "scale-up layer has no address"),
        ([mesh, clos] if rank == 0 else [mesh], "cannot mix layer 0 mesh and layer 1 CLOS"),
    ):
        try:
            probe(group, levels)
        except RuntimeError as error:
            assert expected in str(error), error
        else:
            raise AssertionError(f"Expected topology error containing {expected!r}")

    assert probe(group, [mesh]) == (1, world)
    # Use a fresh group because successful probes are cached by process group.
    other = dist.new_group()
    try:
        separate = dict(clos, net_instance_id=str(rank // (world // 2)))
        assert probe(other, [mesh, separate]) == (2, world // 2)
    finally:
        dist.destroy_process_group(other)
    if rank == 0:
        print("PASS layer 0 mesh, CLOS precedence, mixed groups and malformed reports", flush=True)


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        check(dist.group.WORLD)
    finally:
        dist.destroy_process_group()
