import math

import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.nn import Sequential as Seq, Linear as Lin, ReLU

from BGNN_global_value import device_num_get
from expert_backbone import AblationExpertBackbone, AttentionExpertBackbone, resolve_expert_backbone

device_num = device_num_get()


def _parse_expert_spec(expert_spec):
    if isinstance(expert_spec, dict):
        return expert_spec['name'], dict(expert_spec.get('kwargs', {}))
    if isinstance(expert_spec, (list, tuple)):
        name = expert_spec[0]
        kwargs = dict(expert_spec[1]) if len(expert_spec) > 1 else {}
        return name, kwargs
    return str(expert_spec), {}


def instantiate_expert_backbone(
    expert_spec,
    num_ant_per_chain,
    num_M,
    num_iter,
    P_pow,
    channel,
    rf_max=8,
    expert_ablation=None,
):
    name, extra_kwargs = _parse_expert_spec(expert_spec)
    cls = resolve_expert_backbone(name)
    kwargs = dict(extra_kwargs)
    if cls is AblationExpertBackbone and expert_ablation:
        kwargs.update(expert_ablation)
    if cls in (AblationExpertBackbone, AttentionExpertBackbone):
        kwargs.setdefault('rf_max', rf_max)
    return cls(num_ant_per_chain, num_M, num_iter, P_pow, channel, **kwargs)


class MoERouter(nn.Module):
    def __init__(self, hidden_channels=(16, 16)):
        super().__init__()
        self.mlp = Seq(
            Lin(3, hidden_channels[0]).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(hidden_channels[0], hidden_channels[1]).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(hidden_channels[1], 2).double().to(device=device_num),
        )
        self.temperature = 1.0

    def forward(self, router_input):
        return self.mlp(router_input)


class MoE_BGAT(nn.Module):
    def __init__(
        self,
        num_ant_per_chain,
        num_M,
        num_iter,
        P_pow,
        channel,
        user_range=None,
        rf_range=None,
        snr_db_range=None,
        router_hidden_channels=(16, 16),
        moe_warmup_epochs=50,
        expert_cls=None,
        expert_ablation=None,
        expert_specs=None,
    ):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.user_channel = channel[0, :]
        self.antenna_channel = channel[1, :]
        self.analogue_channel = channel[2, :]
        self.digital_channel = channel[3, :]
        self.user_range = user_range
        self.rf_range = rf_range
        self.snr_db_range = snr_db_range
        self.moe_warmup_epochs = int(moe_warmup_epochs)
        self.moe_enabled = False
        rf_max = int(rf_range[1]) if rf_range is not None else 8

        if expert_specs is not None:
            self.heterogeneous = True
            self.expert_specs = list(expert_specs)
            self.expert_cls = None
            self.experts = nn.ModuleList([
                instantiate_expert_backbone(
                    spec,
                    num_ant_per_chain,
                    num_M,
                    num_iter,
                    P_pow,
                    channel,
                    rf_max=rf_max,
                    expert_ablation=expert_ablation,
                )
                for spec in self.expert_specs
            ])
        else:
            self.heterogeneous = False
            self.expert_specs = None
            if expert_cls is None:
                expert_cls = AblationExpertBackbone
            self.expert_cls = expert_cls
            expert_kwargs = {'rf_max': rf_max}
            if expert_cls in (AblationExpertBackbone, AttentionExpertBackbone):
                if expert_cls is AblationExpertBackbone and expert_ablation:
                    expert_kwargs.update(expert_ablation)
            self.experts = nn.ModuleList([
                expert_cls(num_ant_per_chain, num_M, num_iter, P_pow, channel, **expert_kwargs),
                expert_cls(num_ant_per_chain, num_M, num_iter, P_pow, channel, **expert_kwargs),
            ])

        self.router = MoERouter(router_hidden_channels)
        self.load_balance_loss = None
        self.router_supervised_loss = None
        self.router_partition_loss = None
        self.use_router_supervision = True
        self.force_paper_label_routing = False
        self.last_router_probs = None
        self.last_route_index = None

    def set_epoch(self, epoch_index):
        if int(epoch_index) >= self.moe_warmup_epochs:
            self.enable_moe()
        else:
            self.disable_moe()

    def disable_moe(self):
        self.moe_enabled = False

    def enable_moe(self, sync_experts=True):
        if not self.moe_enabled and sync_experts and not self.heterogeneous:
            self.experts[1].load_state_dict(self.experts[0].state_dict())
        self.moe_enabled = True

    def _normalize_scalar(self, value, value_range):
        if value_range is None:
            return float(value)
        low, high = float(value_range[0]), float(value_range[1])
        if high <= low:
            return float(value)
        return (float(value) - low) / (high - low)

    def _build_router_input(self, num_user, num_rf, P_pow, device, dtype):
        snr_db = 10.0 * math.log10(max(float(P_pow), 1e-12))
        router_input = torch.tensor(
            [
                self._normalize_scalar(num_user, self.user_range),
                self._normalize_scalar(num_rf, self.rf_range),
                self._normalize_scalar(snr_db, self.snr_db_range),
            ],
            dtype=dtype,
            device=device,
        ).unsqueeze(0)
        return router_input

    def _build_router_partition_target(self, router_input):
        score = router_input.mean(dim=-1, keepdim=True)
        centered = (score - 0.5) / 0.15
        return torch.sigmoid(centered)

    def _paper_dl_expert_label(self, num_user, num_rf, P_pow):
        K = int(num_user)
        M = int(self.num_ant_per_chain * num_rf)
        Pt = float(P_pow)
        if K <= 1 or M <= K - 1:
            return 0
        denom = (K - 1) * (M - K + 1)
        if denom <= 0:
            return 0
        p_th = (K ** 2) / denom
        return 1 if Pt > p_th else 0

    def forward(self, H, F_1, num_rf, P_pow=None):
        _, num_user, _ = H.shape
        P = float(self.P_pow if P_pow is None else P_pow)

        if not self.moe_enabled:
            self.last_router_probs = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=H.device)
            self.last_route_index = torch.tensor([0], dtype=torch.long, device=H.device)
            self.load_balance_loss = torch.tensor(0.0, dtype=torch.float64, device=H.device)
            self.router_supervised_loss = torch.tensor(0.0, dtype=torch.float64, device=H.device)
            self.router_partition_loss = torch.tensor(0.0, dtype=torch.float64, device=H.device)
            return self.experts[0](H, F_1, num_rf, P_pow=P)

        router_input = self._build_router_input(num_user, num_rf, P, H.device, torch.float64)

        is_router_trainable = self.use_router_supervision or any(
            p.requires_grad for p in self.router.parameters()
        )
        if is_router_trainable:
            router_logits = self.router(router_input)
            router_probs = torch.softmax(router_logits / self.router.temperature, dim=-1)
        else:
            with torch.no_grad():
                router_logits = self.router(router_input)
                router_probs = torch.softmax(router_logits / self.router.temperature, dim=-1)

        paper_label = self._paper_dl_expert_label(num_user, num_rf, P)
        paper_label_tensor = torch.tensor([paper_label], dtype=torch.long, device=H.device)

        if self.use_router_supervision:
            self.router_supervised_loss = Fnn.cross_entropy(router_logits, paper_label_tensor)
        else:
            self.router_supervised_loss = torch.tensor(0.0, dtype=torch.float64, device=H.device)

        if self.force_paper_label_routing:
            route_index = paper_label_tensor
        else:
            route_index = torch.argmax(router_probs, dim=-1)

        hard_route = Fnn.one_hot(route_index, num_classes=router_probs.shape[-1]).to(router_probs.dtype)
        route_weights = hard_route - router_probs.detach() + router_probs

        self.last_router_probs = router_probs
        self.last_route_index = route_index

        balance_loss = torch.sum((router_probs.mean(dim=0) - 0.5) ** 2)
        entropy = -torch.sum(router_probs * torch.log(router_probs.clamp_min(1e-12)), dim=-1).mean()
        self.load_balance_loss = balance_loss - 0.1 * entropy
        self.router_partition_loss = torch.tensor(0.0, dtype=torch.float64, device=H.device)

        expert_outputs = [expert(H, F_1, num_rf, P_pow=P) for expert in self.experts]
        mixed_outputs = []
        for output_index in range(len(expert_outputs[0])):
            selected_output = sum(
                route_weights[0, expert_index] * expert_outputs[expert_index][output_index]
                for expert_index in range(len(expert_outputs))
            )
            mixed_outputs.append(selected_output)
        return tuple(mixed_outputs)


def build_moe_bgat(
    num_ant_per_chain,
    num_M,
    num_iter,
    P_pow,
    hidden_channel,
    expert_backbone='edge_embed',
    expert_ablation=None,
    expert_specs=None,
    **moe_kwargs,
):
    if expert_specs is not None:
        for idx, spec in enumerate(expert_specs):
            name, _ = _parse_expert_spec(spec)
            cls = resolve_expert_backbone(name)
            print(
                f"MoE expert{idx}: {name} "
                f"({cls.__module__}.{cls.__name__})"
            )
        return MoE_BGAT(
            num_ant_per_chain,
            num_M,
            num_iter,
            P_pow,
            hidden_channel,
            expert_specs=expert_specs,
            expert_ablation=expert_ablation,
            **moe_kwargs,
        )

    if isinstance(expert_backbone, str):
        expert_cls = resolve_expert_backbone(expert_backbone)
    else:
        expert_cls = expert_backbone
    print(
        f"MoE expert backbone: {expert_backbone} "
        f"({expert_cls.__module__}.{expert_cls.__name__})"
    )
    return MoE_BGAT(
        num_ant_per_chain,
        num_M,
        num_iter,
        P_pow,
        hidden_channel,
        expert_cls=expert_cls,
        expert_ablation=expert_ablation,
        **moe_kwargs,
    )
