# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform


def _replay(rank: int, rendezvous: str, mode: str):
    from vllm.distributed.device_communicators.rdna_ar import RdnaAllReduce

    torch.accelerator.set_device_index(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    with torch.cuda.stream(torch.cuda.Stream()):
        ar = RdnaAllReduce(dist.group.WORLD, mode)
        try:
            x = torch.empty(262144, device="cuda", dtype=torch.bfloat16)
            assert ar.reduce(x[1:9]) is None
            graph = torch.cuda.CUDAGraph()
            sizes = (3072, 9216, 8, 49152, 153600, 262144, 3840)
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                results = [ar.reduce(x[:n]) for n in sizes]
            for step in range(32):
                x.fill_(step + 3 * rank)
                graph.replay()
                for n, result in zip(sizes, results):
                    expected = torch.full_like(x[:n], 2 * step + 3)
                    torch.testing.assert_close(result, expected, atol=0, rtol=0)
            dist.barrier()
        finally:
            ar.close()
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["push", "shm"])
def test_rdna_graph_replay_reads_current_step(tmp_path, mode):
    if not current_platform.is_rocm() or torch.accelerator.device_count() != 2:
        pytest.skip("Needs a pair of RDNA4 GPUs")
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("Needs gfx1201")
    if mode == "push" and not all(
        torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)
    ):
        pytest.skip("Push requires PCIe peer access")
    rendezvous = (tmp_path / "gloo").as_uri()
    torch.multiprocessing.spawn(_replay, (rendezvous, mode), nprocs=2)
