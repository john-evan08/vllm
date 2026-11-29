"""Experiment-only fixed projection policies; never imported by production vLLM.

Install before model construction through worker_extension_cls. The before arm
uses the shared projection function with an isolated threshold of zero. The
after arm disables weight gathering before it happens. Only qualification owns
both layouts; fresh timing servers own exactly one layout.
"""

import functools
import os
import types
from collections import Counter

from nixl_dsv3 import Dsv3WorkerExtension


def projection_function(module, threshold):
    original = module.dcp_a2a_v_up_proj_lse_reduce
    function = types.FunctionType(
        original.__code__,
        {**original.__globals__, "_V_UP_PROJ_FIRST_MIN_TOKENS": threshold},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    function.__kwdefaults__ = original.__kwdefaults__
    return function


def install_policy(policy):
    import vllm.v1.attention.ops.dcp as dcp
    from vllm.v1.attention.ops.nixl_dcp import get_nixl_dcp_a2a_workspace

    assert policy in ("nccl", "before", "after", "qualify")
    if policy == "nccl":
        assert os.environ["VLLM_USE_NIXL_DCP_A2A"] == "0"
        return
    assert os.environ["VLLM_USE_NIXL_DCP_A2A"] == "1"
    original_init = dcp.MLADCPManager.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        assert self._use_nixl and self.v_up_proj_combine is not None
        if policy == "after":
            self.v_up_proj_combine = None
        else:
            self.v_up_proj_combine = functools.partial(
                projection_function(dcp, 0), **self.v_up_proj_combine.keywords
            )

    def prepare(self, projected_head_dim):
        if self._output_workspace_ready:
            assert self._projection_dim == projected_head_dim
            return
        heads, latent, dtype = self._output_geometry
        if policy == "after":
            assert projected_head_dim is None
            layouts = {latent: self.nixl_max_num_tokens}
        else:
            assert projected_head_dim is not None and projected_head_dim != latent
            layouts = {projected_head_dim: self.nixl_max_num_tokens}
            if policy == "qualify":
                # Correctness switches run only up to 64 decode rows; prefill
                # uses MHA. Fail on an oversized merge instead of falling back.
                layouts[latent] = 64
        for dim, capacity in layouts.items():
            self._nixl_workspaces[dim] = get_nixl_dcp_a2a_workspace(
                self.group,
                self.device,
                capacity,
                heads,
                dim,
                dtype,
                self.num_ubatches,
            )
        self._projection_dim = projected_head_dim
        self._output_workspace_ready = True

    dcp.MLADCPManager.__init__ = initialize
    dcp.MLADCPManager.prepare_output_workspace = prepare


class ProjectionWorkerExtension(Dsv3WorkerExtension):
    def init_worker_extension(self):
        install_policy(os.environ["DCP_EXPERIMENT_POLICY"])
        self._projection_query_counts = Counter()
        self._projection_counting = False

    def projection_observe(self, enable=False, reset=False):
        if not hasattr(self, "_projection_observer_installed"):
            layers = [
                m
                for m in self.model_runner.model.modules()
                if getattr(m, "dcp_manager", None) is not None
            ]
            assert len(layers) == 61
            impl = layers[0].impl
            original = impl.forward_mqa

            def observed(query, *args, **kwargs):
                if self._projection_counting:
                    self._projection_query_counts[int(query.shape[0])] += 1
                return original(query, *args, **kwargs)

            impl.forward_mqa = observed
            self._projection_observer_installed = True
        result = dict(self._projection_query_counts)
        if reset:
            self._projection_query_counts.clear()
        self._projection_counting = enable
        return {
            "rank": self.rank,
            "query_rows": result,
            "scope": "first MLA layer MQA calls; PIECEWISE eager attention boundary",
        }

    def projection_evidence(self):
        import torch

        layers = [
            m
            for m in self.model_runner.model.modules()
            if getattr(m, "dcp_manager", None) is not None
        ]
        result = self.dsv3_evidence()
        # Count allocations by storage, not views into existing W_UV weights.
        weights = {
            m.W_UV_dcp.untyped_storage().data_ptr(): m.W_UV_dcp.untyped_storage().nbytes()
            for m in layers
            if m.W_UV_dcp is not None
        }
        result["projection"] = {
            "policy": os.environ["DCP_EXPERIMENT_POLICY"],
            "layers": len(layers),
            "gathered_weight_layers": sum(m.W_UV_dcp is not None for m in layers),
            "gathered_weight_storage_bytes": sum(weights.values()),
            "layer_layouts": [sorted(m.dcp_manager._nixl_workspaces) for m in layers],
            "weight_shapes": [
                list(m.W_UV_dcp.shape) if m.W_UV_dcp is not None else None
                for m in layers
            ],
            "allocated_bytes": torch.cuda.memory_allocated(),
        }
        return result

    def projection_switch(self, policy):
        import torch
        import vllm.v1.attention.ops.dcp as dcp

        assert os.environ["DCP_EXPERIMENT_POLICY"] == "qualify"
        assert policy in ("nccl", "nccl-before", "before", "after")
        nccl = policy.startswith("nccl")
        torch.cuda.synchronize()
        layers = [
            m
            for m in self.model_runner.model.modules()
            if getattr(m, "dcp_manager", None) is not None
        ]
        if not hasattr(self, "_projection_saved"):
            self._projection_saved = [
                (
                    m,
                    m.W_UV_dcp,
                    m.dcp_manager.combine,
                    m.dcp_manager.v_up_proj_combine.keywords.copy(),
                )
                for m in layers
            ]
        for layer, weights, nixl_combine, keywords in self._projection_saved:
            manager = layer.dcp_manager
            if nccl:
                manager.combine = functools.partial(
                    dcp.dcp_a2a_lse_reduce,
                    cp_group=manager.group,
                    is_lse_base_on_e=keywords["is_lse_base_on_e"],
                )
            else:
                manager.combine = nixl_combine
            layer.W_UV_dcp = None if policy == "after" else weights
            manager.v_up_proj_combine = (
                None
                if policy == "after"
                else functools.partial(
                    dcp.dcp_a2a_v_up_proj_lse_reduce
                    if policy == "nccl"
                    else projection_function(dcp, 0),
                    **{**keywords, "combine": manager.combine},
                )
            )
        os.environ["VLLM_USE_NIXL_DCP_A2A"] = "0" if nccl else "1"
        torch.cuda.synchronize()
        return {"policy": policy, "layers": len(layers)}
