"""Attention-Adapter expert backbone (edge pseudo-features + AggAttention)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential as Seq, Linear as Lin, ReLU, Sigmoid, Tanh

from BGNN_global_value import device_num_get

device_num = device_num_get()

FEAT_DIM = 7


def _h_blocks(H, num_rf, npc):
    batch_size, num_user, num_ant_2 = H.shape
    num_ant = int(num_ant_2 / 2)
    H_real_blk = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, npc)
    H_imag_blk = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, npc)
    h_local = torch.cat([H_real_blk, H_imag_blk], dim=-1)
    return h_local


class BGNNFeatureEngineer:
    def _extract_antenna_features(self, H_complex):
        mag_sq = torch.abs(H_complex) ** 2
        real_val, imag_val = H_complex.real, H_complex.imag
        s = mag_sq.sum(dim=1, keepdim=True)
        mx = mag_sq.max(dim=1, keepdim=True)[0]
        mu = mag_sq.mean(dim=1, keepdim=True)
        std = mag_sq.std(dim=1, keepdim=True, correction=0)
        logm = torch.log1p(mu)
        re_m = real_val.mean(dim=1, keepdim=True)
        im_m = imag_val.mean(dim=1, keepdim=True)
        return torch.cat([s, mx, mu, std, logm, re_m, im_m], dim=1).transpose(1, 2)

    def _extract_user_features(self, H_complex):
        mag_sq = torch.abs(H_complex) ** 2
        real_val, imag_val = H_complex.real, H_complex.imag
        s = mag_sq.sum(dim=2, keepdim=True)
        mx = mag_sq.max(dim=2, keepdim=True)[0]
        mu = mag_sq.mean(dim=2, keepdim=True)
        std = mag_sq.std(dim=2, keepdim=True, correction=0)
        logm = torch.log1p(mu)
        re_m = real_val.mean(dim=2, keepdim=True)
        im_m = imag_val.mean(dim=2, keepdim=True)
        return torch.cat([s, mx, mu, std, logm, re_m, im_m], dim=-1)

    def build_initial_features(self, H_complex):
        return self._extract_antenna_features(H_complex), self._extract_user_features(H_complex)


class AggAttention(nn.Module):
    def __init__(self, pseudo_dim=FEAT_DIM, hid_dim=32, num_layers=1):
        super().__init__()
        d = int(hid_dim)
        self.num_layers = max(1, int(num_layers))
        self.Wq = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.Wk = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.scale = d ** -0.5
        self.log_tau = nn.Parameter(
            torch.zeros((self.num_layers,), dtype=torch.float64, device=device_num)
        )
        self.mix_logit = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))

    def _tau(self, layer_idx=None):
        if layer_idx is None:
            log_tau = self.log_tau.mean()
        else:
            li = int(max(0, min(self.num_layers - 1, int(layer_idx))))
            log_tau = self.log_tau[li]
        return torch.exp(torch.clamp(log_tau, min=-4.0, max=4.0)).clamp(min=0.15, max=20.0)

    def scores(self, z_u, z_r):
        Q = self.Wq(z_u)
        K = self.Wk(z_r)
        return (Q * K).sum(dim=-1) * self.scale

    def pool_b_over_rf(self, B, z_u, z_r, layer_idx=None):
        B_k = B.permute(0, 2, 1, 3)
        sum_out = B_k.sum(dim=2)
        s = self.scores(z_u, z_r)
        tau = self._tau(layer_idx).to(dtype=s.dtype, device=s.device)
        w = F.softmax(s / tau, dim=2)
        attn_out = (w.unsqueeze(-1) * B_k).sum(dim=2)
        alpha = torch.sigmoid(self.mix_logit).to(dtype=attn_out.dtype, device=attn_out.device)
        return alpha * attn_out + (1.0 - alpha) * sum_out

    def pool_c_over_user(self, C, z_u, z_r, layer_idx=None):
        sum_out = C.sum(dim=1)
        s = self.scores(z_u, z_r)
        tau = self._tau(layer_idx).to(dtype=s.dtype, device=s.device)
        w = F.softmax(s / tau, dim=1)
        attn_out = (w.unsqueeze(-1) * C).sum(dim=1)
        alpha = torch.sigmoid(self.mix_logit).to(dtype=attn_out.dtype, device=attn_out.device)
        return alpha * attn_out + (1.0 - alpha) * sum_out


class EdgePseudoMLPs(nn.Module):
    def __init__(self, num_ant_per_chain, num_M, pseudo_dim=FEAT_DIM, hid_dim=128):
        super().__init__()
        self.pseudo_dim = int(pseudo_dim)
        self.num_M = int(num_M)
        in_dim = 2 * num_ant_per_chain + 2 * self.pseudo_dim + self.num_M
        hid = int(hid_dim)
        self.mlp_user = Seq(
            Lin(in_dim, hid).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(hid, self.pseudo_dim).double().to(device=device_num),
        )
        self.mlp_rf = Seq(
            Lin(in_dim, hid).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(hid, self.pseudo_dim).double().to(device=device_num),
        )

    def forward(self, h_local, z_u, z_r, prev_user_state, prev_rf_state):
        batch_size, num_user, num_rf, _ = h_local.shape
        x_base = torch.cat([h_local.to(dtype=z_u.dtype, device=z_u.device), z_u, z_r], dim=-1)
        u_state = prev_user_state.unsqueeze(2).expand(batch_size, num_user, num_rf, self.num_M)
        r_state = prev_rf_state.unsqueeze(1).expand(batch_size, num_user, num_rf, self.num_M)
        x_user = torch.cat([x_base, u_state.to(dtype=z_u.dtype, device=z_u.device)], dim=-1)
        x_rf = torch.cat([x_base, r_state.to(dtype=z_u.dtype, device=z_u.device)], dim=-1)
        return self.mlp_user(x_user), self.mlp_rf(x_rf)


def MLP(channels):
    return Seq(
        *[
            Seq(
                Lin(channels[i - 1], channels[i]).double().to(device=device_num),
                ReLU().double().to(device=device_num),
            )
            for i in range(1, len(channels))
        ]
    )


class User_message_generate(nn.Module):
    def __init__(self, num_ant_per_chain, user_channel, num_M):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.user_channel = [int(x) for x in user_channel.tolist()] if isinstance(user_channel, torch.Tensor) else list(user_channel)
        self.mlp = Seq(
            *[
                MLP(self.user_channel),
                Seq(
                    Lin(self.user_channel[-1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, H, z_u=None, z_r=None, agg=None, layer_idx=None):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2 / 2)
        num_rf = B.shape[1]
        apc = self.num_ant_per_chain
        if agg is not None and z_u is not None and z_r is not None:
            B_norm = agg.pool_b_over_rf(B, z_u, z_r, layer_idx=layer_idx)
        else:
            B_norm = torch.sum(B, dim=1)
        H_r = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, apc)
        H_i = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, apc)
        D_exp = D.unsqueeze(2).expand(batch_size, num_user, num_rf, 2).permute(1, 2, 0, 3).reshape(
            num_user * num_rf * batch_size, 2
        )
        B_exp = B_norm.unsqueeze(2).expand(batch_size, num_user, num_rf, self.num_M).permute(1, 2, 0, 3).reshape(
            num_user * num_rf * batch_size, self.num_M
        )
        H_r_exp = H_r.permute(1, 2, 0, 3).reshape(num_user * num_rf * batch_size, apc)
        H_i_exp = H_i.permute(1, 2, 0, 3).reshape(num_user * num_rf * batch_size, apc)
        data_input = torch.cat([D_exp, B_exp, H_r_exp, H_i_exp], dim=1)
        data_output = self.mlp(data_input)
        return data_output.view(num_user, num_rf, batch_size, self.num_M).permute(2, 0, 1, 3)


class Antenna_message_generate(nn.Module):
    def __init__(self, num_ant_per_chain, antenna_channel, num_M):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.antenna_channel = [int(x) for x in antenna_channel.tolist()] if isinstance(antenna_channel, torch.Tensor) else list(antenna_channel)
        self.mlp = Seq(
            *[
                MLP(self.antenna_channel),
                Seq(
                    Lin(self.antenna_channel[-1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, C, F, H, z_u=None, z_r=None, agg=None, layer_idx=None):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2 / 2)
        num_rf = F.shape[2]
        apc = self.num_ant_per_chain
        if agg is not None and z_u is not None and z_r is not None:
            C_norm = agg.pool_c_over_user(C, z_u, z_r, layer_idx=layer_idx)
        else:
            C_norm = torch.sum(C, dim=1)
        H_r = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, apc)
        H_i = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, apc)
        F_blk = F.permute(0, 2, 1).unsqueeze(2).expand(batch_size, num_rf, num_user, 2 * apc)
        C_blk = C_norm.unsqueeze(2).expand(batch_size, num_rf, num_user, self.num_M)
        F_sn = F_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, 2 * apc)
        C_sn = C_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, self.num_M)
        H_r_sn = H_r.permute(2, 1, 0, 3).reshape(num_rf * num_user * batch_size, apc)
        H_i_sn = H_i.permute(2, 1, 0, 3).reshape(num_rf * num_user * batch_size, apc)
        data_input = torch.cat([F_sn, C_sn, H_r_sn, H_i_sn], dim=1)
        data_output = self.mlp(data_input)
        return data_output.view(num_rf, num_user, batch_size, self.num_M).permute(2, 0, 1, 3)


class Analogue_update(nn.Module):
    def __init__(self, num_ant_per_chain, analogue_channel, num_M):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.analogue_channel = [int(x) for x in analogue_channel.tolist()] if isinstance(analogue_channel, torch.Tensor) else list(analogue_channel)
        self.mlp = Seq(
            *[
                MLP(self.analogue_channel),
                Seq(
                    Lin(self.analogue_channel[-1], 2 * num_ant_per_chain).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )
        self.weight_1 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.weight_1.data.fill_(1.0)

    def forward(self, C, F, F_0, z_u=None, z_r=None, agg=None, layer_idx=None):
        batch_size = C.shape[0]
        num_rf = C.shape[2]
        if agg is not None and z_u is not None and z_r is not None:
            C_norm = agg.pool_c_over_user(C, z_u, z_r, layer_idx=layer_idx)
        else:
            C_norm = torch.sum(C, dim=1)
        data_input = torch.cat([C_norm, F.permute(0, 2, 1)], dim=-1).reshape(
            batch_size * num_rf, self.analogue_channel[0]
        )
        data_output = self.mlp(data_input)
        F_temp_1 = data_output.view(batch_size, num_rf, 2 * self.num_ant_per_chain).permute(0, 2, 1)
        w = self.weight_1.to(dtype=F_temp_1.dtype, device=F_temp_1.device)
        F_temp = F_temp_1 + w * F_0
        F_2 = torch.abs(
            F_temp[:, np.arange(0, self.num_ant_per_chain), :]
            + 1j * F_temp[:, np.arange(0, self.num_ant_per_chain) + self.num_ant_per_chain, :]
        )
        F_3 = torch.cat([F_2, F_2], dim=1)
        return F_temp / F_3


class Digital_update(nn.Module):
    def __init__(self, digital_channel, num_M):
        super().__init__()
        self.num_M = num_M
        self.digital_channel = [int(x) for x in digital_channel.tolist()] if isinstance(digital_channel, torch.Tensor) else list(digital_channel)
        self.mlp = Seq(
            *[
                MLP(self.digital_channel),
                Seq(
                    Lin(self.digital_channel[-1], 2).double().to(device=device_num),
                    Sigmoid().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, P_pow_normalized, D_0, z_u=None, z_r=None, agg=None, layer_idx=None):
        batch_size = B.shape[0]
        if agg is not None and z_u is not None and z_r is not None:
            B_norm = agg.pool_b_over_rf(B, z_u, z_r, layer_idx=layer_idx)
        else:
            B_norm = torch.sum(B, dim=1)
        data_input = torch.cat([D, B_norm], dim=-1).reshape(batch_size * B.shape[2], self.digital_channel[0])
        D_temp = self.mlp(data_input).view(batch_size, B.shape[2], 2)
        D_sum = torch.sum(D_temp, dim=1, keepdim=True)
        return P_pow_normalized * (D_temp / D_sum)


class AttentionAdapterExpertBackbone(nn.Module):
    """Attention-Adapter backbone for low-SNR MoE expert (expert0)."""

    def __init__(self, num_ant_per_chain, num_M, num_iter, P_pow, channel, use_gate_residual=False, **_ignored):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.use_gate_residual = bool(use_gate_residual)
        self.user_channel = channel[0, :]
        self.antenna_channel = channel[1, :]
        self.analogue_channel = channel[2, :]
        self.digital_channel = channel[3, :]
        self.edge_mlps = EdgePseudoMLPs(num_ant_per_chain, num_M, pseudo_dim=FEAT_DIM, hid_dim=128)
        self.agg_attn = AggAttention(pseudo_dim=FEAT_DIM, hid_dim=32, num_layers=self.num_iter)
        self._fe = BGNNFeatureEngineer()
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(self.digital_channel, num_M)
        self.user_gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))
        self.rf_gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))

    def _fuse_edge_state(self, prev_state, new_state, gate_logit):
        g = torch.sigmoid(gate_logit).to(dtype=new_state.dtype, device=new_state.device)
        return (1.0 - g) * prev_state + g * new_state

    def _init_edge_pseudo_from_H(self, H, num_rf, out_device, out_dtype=torch.float64):
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        Rf = int(num_rf)
        apc = self.num_ant_per_chain
        Hc = torch.complex(H[:, :, :num_ant].to(out_dtype), H[:, :, num_ant:num_ant_2].to(out_dtype))
        ant7, usr7 = self._fe.build_initial_features(Hc)
        rf7 = ant7[:, : Rf * apc, :].reshape(batch_size, Rf, apc, FEAT_DIM).mean(dim=2)
        z_u = usr7.unsqueeze(2).expand(batch_size, num_user, Rf, FEAT_DIM).to(device=out_device, dtype=out_dtype)
        z_r = rf7.unsqueeze(1).expand(batch_size, num_user, Rf, FEAT_DIM).to(device=out_device, dtype=out_dtype)
        return z_u, z_r

    def forward(self, H, F_1, num_rf, P_pow=None):
        from expert_backbone import Sum_rate_cal

        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        apc = self.num_ant_per_chain
        P = float(self.P_pow if P_pow is None else P_pow)
        Rf = int(num_rf)
        dev = H.device
        dt = torch.float64

        D = (P / (num_user * self.num_ant_per_chain)) * torch.ones(
            [batch_size, num_user, 2], device=dev, dtype=dt
        )
        D_0 = D
        F_init = torch.stack([F_1[:, nr * apc: (nr + 1) * apc, nr] for nr in range(Rf)], dim=2)
        F = torch.cat([F_init.real.to(dt), F_init.imag.to(dt)], dim=1)
        F_0 = F
        B = torch.randn([batch_size, Rf, num_user, self.num_M], device=dev, dtype=dt)
        Rate_iter = torch.zeros([batch_size, 2, self.num_iter], device=dev, dtype=dt)

        z_u, z_r = self._init_edge_pseudo_from_H(H, Rf, out_device=dev, out_dtype=dt)
        prev_user_state = torch.zeros([batch_size, num_user, self.num_M], device=dev, dtype=dt)
        prev_rf_state = torch.zeros([batch_size, Rf, self.num_M], device=dev, dtype=dt)

        for ni in np.arange(0, self.num_iter):
            hloc = _h_blocks(H, Rf, apc).to(device=dev, dtype=z_u.dtype)
            z_u_new, z_r_new = self.edge_mlps(hloc, z_u, z_r, prev_user_state, prev_rf_state)
            if self.use_gate_residual:
                z_u = self._fuse_edge_state(z_u, z_u_new, self.user_gate_logit)
                z_r = self._fuse_edge_state(z_r, z_r_new, self.rf_gate_logit)
            else:
                z_u, z_r = z_u_new, z_r_new

            C = self.C_func(D, B, H, z_u=z_u, z_r=z_r, agg=self.agg_attn, layer_idx=ni)
            F = self.F_func(C, F, F_0, z_u=z_u, z_r=z_r, agg=self.agg_attn, layer_idx=ni)
            Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
            Rate_iter[:, 0, ni] = Rate_1.squeeze()
            B = self.B_func(C, F, H, z_u=z_u, z_r=z_r, agg=self.agg_attn, layer_idx=ni)
            D = self.D_func(
                D, B, P / self.num_ant_per_chain, D_0,
                z_u=z_u, z_r=z_r, agg=self.agg_attn, layer_idx=ni,
            )
            prev_user_state = self.agg_attn.pool_b_over_rf(B, z_u, z_r, layer_idx=ni)
            prev_rf_state = self.agg_attn.pool_c_over_user(C, z_u, z_r, layer_idx=ni)
            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()

        return F_2, V, Rate_iter, D
