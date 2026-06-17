import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.nn import (
    Sequential as Seq,
    Linear as Lin,
    ReLU,
    Sigmoid,
    Tanh,
)

from BGNN_global_value import device_num_get

device_num = device_num_get()

FEAT_DIM = 7


def _h_blocks(H, num_rf, npc):
    batch_size, num_user, num_ant_2 = H.shape
    num_ant = int(num_ant_2 / 2)
    H_real_blk = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, npc)
    H_imag_blk = H[:, :, num_ant: num_ant * 2].reshape(batch_size, num_user, num_rf, npc)
    return torch.cat([H_real_blk, H_imag_blk], dim=-1)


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
    def __init__(self, pseudo_dim=FEAT_DIM, hid_dim=32):
        super().__init__()
        d = int(hid_dim)
        self.Wq = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.Wk = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.scale = d ** -0.5
        self.log_tau = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))
        self.mix_logit = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))

    def _tau(self):
        return torch.exp(torch.clamp(self.log_tau, min=-4.0, max=4.0)).clamp(min=0.15, max=20.0)

    def scores(self, z_u, z_r):
        Q = self.Wq(z_u)
        K = self.Wk(z_r)
        return (Q * K).sum(dim=-1) * self.scale

    def pool_b_over_rf(self, B, z_u, z_r):
        B_k = B.permute(0, 2, 1, 3)
        sum_out = B_k.sum(dim=2)
        s = self.scores(z_u, z_r)
        tau = self._tau().to(dtype=s.dtype, device=s.device)
        w = Fnn.softmax(s / tau, dim=2)
        attn_out = (w.unsqueeze(-1) * B_k).sum(dim=2)
        alpha = torch.sigmoid(self.mix_logit).to(dtype=attn_out.dtype, device=attn_out.device)
        return alpha * attn_out + (1.0 - alpha) * sum_out

    def pool_c_over_user(self, C, z_u, z_r):
        sum_out = C.sum(dim=1)
        s = self.scores(z_u, z_r)
        tau = self._tau().to(dtype=s.dtype, device=s.device)
        w = Fnn.softmax(s / tau, dim=1)
        attn_out = (w.unsqueeze(-1) * C).sum(dim=1)
        alpha = torch.sigmoid(self.mix_logit).to(dtype=attn_out.dtype, device=attn_out.device)
        return alpha * attn_out + (1.0 - alpha) * sum_out


class EdgePseudoMLPs(nn.Module):
    def __init__(self, num_ant_per_chain, pseudo_dim=FEAT_DIM, hid_dim=128):
        super().__init__()
        self.pseudo_dim = int(pseudo_dim)
        in_dim = 2 * num_ant_per_chain + 2 * self.pseudo_dim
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

    def forward(self, h_local, z_u, z_r):
        x = torch.cat(
            [h_local.to(dtype=z_u.dtype, device=z_u.device), z_u, z_r],
            dim=-1,
        )
        return self.mlp_user(x), self.mlp_rf(x)


def MLP(channels, batch_norm=True):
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
    def __init__(self, num_ant_per_chain, user_channel, num_M, operation='mean'):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.user_channel = user_channel
        self.mlp = MLP(user_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(user_channel[len(user_channel) - 1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, H, z_u=None, z_r=None, agg=None):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2 / 2)
        num_rf = B.shape[1]
        apc = self.num_ant_per_chain

        if agg is not None and z_u is not None and z_r is not None:
            B_norm = agg.pool_b_over_rf(B, z_u, z_r)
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
    def __init__(self, num_ant_per_chain, antenna_channel, num_M, operation='mean'):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.antenna_channel = antenna_channel
        self.mlp = MLP(antenna_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(antenna_channel[len(antenna_channel) - 1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, C, F, H, z_u=None, z_r=None, agg=None):
        batch_size, num_user, num_ant_2 = H.size()
        num_ant = int(num_ant_2 / 2)
        num_rf = F.shape[2]
        apc = self.num_ant_per_chain

        if agg is not None and z_u is not None and z_r is not None:
            C_norm = agg.pool_c_over_user(C, z_u, z_r)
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
    def __init__(self, num_ant_per_chain, analogue_channel, num_M, operation='mean'):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.analogue_channel = analogue_channel
        self.mlp = MLP(analogue_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(analogue_channel[len(analogue_channel) - 1], 2 * num_ant_per_chain).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )
        self.weight_1 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.weight_1.data.fill_(1.0)

    def forward(self, C, F, F_0, z_u=None, z_r=None, agg=None):
        batch_size = C.shape[0]
        num_rf = C.shape[2]

        if agg is not None and z_u is not None and z_r is not None:
            C_norm = agg.pool_c_over_user(C, z_u, z_r)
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
    def __init__(self, digital_channel, num_M, operation='mean'):
        super().__init__()
        self.num_M = num_M
        self.digital_channel = digital_channel
        self.mlp = MLP(digital_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(digital_channel[len(digital_channel) - 1], 2).double().to(device=device_num),
                    Sigmoid().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, P_pow_normalized, D_0, z_u=None, z_r=None, agg=None):
        batch_size = B.shape[0]
        num_user = B.shape[2]

        if agg is not None and z_u is not None and z_r is not None:
            B_norm = agg.pool_b_over_rf(B, z_u, z_r)
        else:
            B_norm = torch.sum(B, dim=1)

        data_input = torch.cat([D, B_norm], dim=-1).reshape(batch_size * num_user, self.digital_channel[0])
        dat_output = self.mlp(data_input)
        D_temp = dat_output.view(batch_size, num_user, 2)
        D_sum = torch.sum(D_temp, dim=1, keepdim=True)
        return P_pow_normalized * (D_temp / D_sum)


def W_generate(C):
    batch_size, size_1, size_2, num_M = C.size()
    sum_rf = torch.sum(C, dim=2)
    return torch.cat([C, sum_rf.unsqueeze(2) - C], dim=-1)


def generalBF_generate(D, H, F_1, num_ant_per_chain):
    batch_size, num_user, num_ant = H.shape
    num_rf = F_1.shape[2]
    apc = num_ant_per_chain
    device = H.device
    dtype_c = torch.complex128
    F = torch.zeros(batch_size, num_ant, num_rf, dtype=dtype_c, device=device)
    for nr in range(num_rf):
        F[:, nr * apc: (nr + 1) * apc, nr] = F_1[:, :, nr]

    temp_H = torch.bmm(H, F)
    L = num_rf
    eye = torch.eye(L, dtype=dtype_c, device=device).unsqueeze(0).expand(batch_size, L, L)
    wq = D[:, :, 1]
    rank_sum = torch.einsum('bk,bkl,bkm->blm', wq, temp_H.conj(), temp_H)
    noise_mat = eye + rank_sum
    rhs = temp_H.conj().permute(0, 2, 1)
    upper_all = torch.linalg.solve(noise_mat, rhs)
    norms = torch.linalg.vector_norm(upper_all, dim=1)
    scale = torch.sqrt(D[:, :, 0]) / norms
    V_1 = upper_all * scale.unsqueeze(1)
    return F, V_1


class MLPExpertBackbone(nn.Module):
    """Classic sum-pooling BGNN expert without edge attention."""

    def __init__(self, num_ant_per_chain, num_M, num_iter, P_pow, channel):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.user_channel = channel[0, :]
        self.antenna_channel = channel[1, :]
        self.analogue_channel = channel[2, :]
        self.digital_channel = channel[3, :]
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(self.digital_channel, num_M)

    def forward(self, H, F_1, num_rf, P_pow=None):
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        apc = self.num_ant_per_chain
        P = float(self.P_pow if P_pow is None else P_pow)

        D = (P / (num_user * self.num_ant_per_chain)) * torch.ones(
            [batch_size, num_user, 2], dtype=torch.float64, device=device_num
        )
        D_0 = D
        F_init = torch.stack([F_1[:, nr * apc: (nr + 1) * apc, nr] for nr in range(num_rf)], dim=2)
        F = torch.cat([F_init.real, F_init.imag], dim=1)
        F_0 = F
        B = torch.randn([batch_size, num_rf, num_user, self.num_M], dtype=torch.float64, device=device_num)
        Rate_iter = torch.zeros([batch_size, 2, self.num_iter], dtype=torch.float64, device=device_num)

        for ni in np.arange(0, self.num_iter):
            C = self.C_func(D, B, H)
            F = self.F_func(C, F, F_0)
            Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
            Rate_iter[:, 0, ni] = Rate_1.squeeze()
            B = self.B_func(C, F, H)
            D = self.D_func(D, B, P / self.num_ant_per_chain, D_0)
            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()

        return F_2, V, Rate_iter, D


class AttentionExpertBackbone(nn.Module):
    """BGNN expert with learnable edge attention aggregation."""

    def __init__(self, num_ant_per_chain, num_M, num_iter, P_pow, channel):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.user_channel = channel[0, :]
        self.antenna_channel = channel[1, :]
        self.analogue_channel = channel[2, :]
        self.digital_channel = channel[3, :]
        self.edge_mlps = EdgePseudoMLPs(num_ant_per_chain, pseudo_dim=FEAT_DIM, hid_dim=128)
        self.agg_attn = AggAttention(pseudo_dim=FEAT_DIM, hid_dim=32)
        self._fe = BGNNFeatureEngineer()
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(self.digital_channel, num_M)

    def _init_edge_pseudo_from_H(self, H, num_rf, out_device, out_dtype=torch.float64):
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        Rf = int(num_rf)
        apc = self.num_ant_per_chain

        Hc = torch.complex(
            H[:, :, :num_ant].to(out_dtype),
            H[:, :, num_ant:num_ant_2].to(out_dtype),
        )
        ant7, usr7 = self._fe.build_initial_features(Hc)
        rf7 = ant7[:, :Rf * apc, :].reshape(batch_size, Rf, apc, FEAT_DIM).mean(dim=2)
        z_u = usr7.unsqueeze(2).expand(batch_size, num_user, Rf, FEAT_DIM).to(
            device=out_device, dtype=out_dtype
        )
        z_r = rf7.unsqueeze(1).expand(batch_size, num_user, Rf, FEAT_DIM).to(
            device=out_device, dtype=out_dtype
        )
        return z_u, z_r

    def forward(self, H, F_1, num_rf, P_pow=None):
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        apc = self.num_ant_per_chain
        P = float(self.P_pow if P_pow is None else P_pow)
        Rf = int(num_rf)

        D = (P / (num_user * self.num_ant_per_chain)) * torch.ones(
            [batch_size, num_user, 2], dtype=torch.float64, device=device_num
        )
        D_0 = D
        F_init = torch.stack([F_1[:, nr * apc: (nr + 1) * apc, nr] for nr in range(Rf)], dim=2)
        F = torch.cat([F_init.real, F_init.imag], dim=1)
        F_0 = F
        B = torch.randn([batch_size, Rf, num_user, self.num_M], dtype=torch.float64, device=device_num)
        Rate_iter = torch.zeros([batch_size, 2, self.num_iter], dtype=torch.float64, device=device_num)

        z_u, z_r = self._init_edge_pseudo_from_H(H, Rf, out_device=device_num, out_dtype=torch.float64)

        for ni in np.arange(0, self.num_iter):
            hloc = _h_blocks(H, Rf, apc).to(device=device_num, dtype=torch.float64)
            z_u, z_r = self.edge_mlps(hloc, z_u, z_r)
            C = self.C_func(D, B, H, z_u=z_u, z_r=z_r, agg=self.agg_attn)
            F = self.F_func(C, F, F_0, z_u=z_u, z_r=z_r, agg=self.agg_attn)
            Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
            Rate_iter[:, 0, ni] = Rate_1.squeeze()
            B = self.B_func(C, F, H, z_u=z_u, z_r=z_r, agg=self.agg_attn)
            D = self.D_func(D, B, P / self.num_ant_per_chain, D_0, z_u=z_u, z_r=z_r, agg=self.agg_attn)
            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()

        return F_2, V, Rate_iter, D


EXPERT_BACKBONE_REGISTRY = {
    'mlp': MLPExpertBackbone,
    'attention': AttentionExpertBackbone,
}


def resolve_expert_backbone(name):
    if name not in EXPERT_BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown expert_backbone={name!r}; choose from {list(EXPERT_BACKBONE_REGISTRY)}"
        )
    return EXPERT_BACKBONE_REGISTRY[name]


def Sum_rate_cal(H, F, D, num_ant_per_chain, num_ant, num_ant_2):
    F_c = (
        F[:, np.arange(0, num_ant_per_chain), :]
        + 1j * F[:, np.arange(0, num_ant_per_chain) + num_ant_per_chain, :]
    )
    F_temp = F_c.type(torch.complex128)
    H_1 = H[:, :, 0:num_ant] + 1j * H[:, :, num_ant:num_ant_2]
    F_1, V = generalBF_generate(D, H_1, F_temp, num_ant_per_chain)
    a = Sum_rate(H_1, F_1, V)
    return F_1, V, a


def Sum_rate(H, F, V):
    temp = torch.abs(torch.matmul(torch.matmul(H, F), V)) ** 2
    signal_power = torch.diagonal(temp, dim1=-2, dim2=-1)
    signal_noise_power = temp.sum(dim=-1)
    denom = (signal_noise_power - signal_power + 1).clamp_min(1e-30)
    per_user = torch.log2(1.0 + signal_power / denom)
    return per_user.sum(dim=-1, keepdim=True)
