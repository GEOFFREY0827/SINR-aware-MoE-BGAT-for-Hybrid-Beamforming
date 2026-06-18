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

EDGE_FEAT_DIM = 4


def beamspace_edge_feat(H, F, num_ant_per_chain, num_rf):
    """Per-edge beamspace features [batch, user, rf, 4], fixed dim, updated with current F."""
    batch_size, num_user, num_ant_2 = H.shape
    num_ant = int(num_ant_2 / 2)
    apc = int(num_ant_per_chain)
    rf = int(num_rf)
    dtype = H.dtype

    H_c = torch.complex(H[:, :, :num_ant], H[:, :, num_ant:])
    F_c = torch.complex(F[:, :apc, :], F[:, apc:, :])
    H_blk = H_c.reshape(batch_size, num_user, rf, apc)
    F_rf = F_c.permute(0, 2, 1)

    H_eff = torch.sum(H_blk.conj() * F_rf.unsqueeze(1), dim=-1)
    h_norm_sq = torch.sum(H_blk.abs() ** 2, dim=-1).clamp_min(1e-12)
    heff_norm_sq = (H_eff.abs() ** 2).clamp_min(0.0)

    f_norm_sq = torch.sum(F_rf.abs() ** 2, dim=-1, keepdim=True).clamp_min(1e-12)
    scale = H_eff.unsqueeze(-1) / f_norm_sq.unsqueeze(1)
    proj = F_rf.unsqueeze(1) * scale
    h_res = H_blk - proj
    res_norm = torch.sqrt(torch.sum(h_res.abs() ** 2, dim=-1).clamp_min(0.0))
    h_norm = torch.sqrt(h_norm_sq)
    residual_ratio = (res_norm / h_norm).clamp(0.0, 1.0)

    return torch.stack(
        [
            H_eff.real.to(dtype=dtype),
            H_eff.imag.to(dtype=dtype),
            torch.log1p(heff_norm_sq.to(dtype=dtype)),
            residual_ratio.to(dtype=dtype),
        ],
        dim=-1,
    )


def heff_user_rows_from_edge_feat(edge_feat, rf_max):
    """Extract padded equivalent-channel rows [batch, user, 2*rf_max] from beamspace edge features."""
    re_part = edge_feat[..., 0]
    im_part = edge_feat[..., 1]
    rows = torch.cat([re_part, im_part], dim=-1)
    batch_size, num_user, row_dim = rows.shape
    if row_dim < 2 * rf_max:
        pad = torch.zeros(
            batch_size,
            num_user,
            2 * rf_max - row_dim,
            dtype=rows.dtype,
            device=rows.device,
        )
        rows = torch.cat([rows, pad], dim=-1)
    elif row_dim > 2 * rf_max:
        rows = rows[:, :, : 2 * rf_max]
    return rows


def _h_blocks(H, num_rf, npc):
    batch_size, num_user, num_ant_2 = H.shape
    num_ant = int(num_ant_2 / 2)
    H_real_blk = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, npc)
    H_imag_blk = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, npc)
    h_local = torch.cat([H_real_blk, H_imag_blk], dim=-1).double()
    return H_real_blk, H_imag_blk, h_local


class EdgeEmbedAttention(nn.Module):
    """Legacy edge attention: learned 64-d edge embed + M2K/K2M weights + global gate."""

    def __init__(self, num_M, num_ant_per_chain, edge_dim=64):
        super().__init__()
        self.num_M = num_M
        self.npc = num_ant_per_chain
        self.edge_dim = edge_dim
        d = edge_dim
        in_dim = 2 * num_M + 2 * num_ant_per_chain
        hid = max(128, edge_dim)
        self.edge_mlp = Seq(
            Lin(in_dim, hid).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(hid, edge_dim).double().to(device=device_num),
        )
        self.Wq_m2k = Lin(d, d, bias=False).double().to(device=device_num)
        self.Wk_m2k = Lin(d, d, bias=False).double().to(device=device_num)
        self.Wq_k2m = Lin(d, d, bias=False).double().to(device=device_num)
        self.Wk_k2m = Lin(d, d, bias=False).double().to(device=device_num)
        self.scale = d ** -0.5
        self.edge_gate_logit = Seq(
            Lin(edge_dim, max(8, edge_dim // 2)).double().to(device=device_num),
            ReLU().double().to(device=device_num),
            Lin(max(8, edge_dim // 2), 1).double().to(device=device_num),
        )
        self.node_from_edge = Lin(edge_dim, num_M).double().to(device=device_num)

    def forward(self, U, R, H, num_rf):
        Bsz, K, _ = U.shape
        Rf = int(num_rf)
        _, _, hloc = _h_blocks(H, Rf, self.npc)
        Ue = U.unsqueeze(2).expand(Bsz, K, Rf, self.num_M)
        Re = R.unsqueeze(1).expand(Bsz, K, Rf, self.num_M)
        x = torch.cat([Ue, Re, hloc.double()], dim=-1)
        E = self.edge_mlp(x)

        Qm, Km = self.Wq_m2k(E), self.Wk_m2k(E)
        s_m2k = (Qm * Km).sum(dim=-1) * self.scale
        w_m2k = Fnn.softmax(s_m2k, dim=2)

        Qk, Kk = self.Wq_k2m(E), self.Wk_k2m(E)
        s_k2m = (Qk * Kk).sum(dim=-1) * self.scale
        w_k2m = Fnn.softmax(s_k2m, dim=1)

        logit_g = self.edge_gate_logit(E).squeeze(-1)
        w_g = Fnn.softmax(logit_g.reshape(Bsz, -1), dim=-1).reshape(Bsz, K, Rf)

        wm = w_m2k * w_g
        wm = wm / wm.sum(dim=2, keepdim=True).clamp_min(1e-9)
        wk = w_k2m * w_g
        wk = wk / wk.sum(dim=1, keepdim=True).clamp_min(1e-9)

        nf = self.node_from_edge(E)
        U_out = (wm.unsqueeze(-1) * nf).sum(dim=2)
        R_out = (wk.unsqueeze(-1) * nf).sum(dim=1)
        wr_for_rf = wk.permute(0, 2, 1)
        return wm, wr_for_rf, U_out, R_out


def _digital_channel_sizes(num_M, rf_max, use_user_user_attn, use_beamspace_edge_feat):
    dim = 2 + int(num_M)
    if use_user_user_attn:
        dim += int(num_M)
    if use_beamspace_edge_feat:
        dim += 2 * int(rf_max)
    return torch.tensor([dim, 200, 200], dtype=torch.float64, device=device_num)


def _attention_channel_sizes(num_ant_per_chain, num_M, rf_max):
    user_channel = torch.tensor(
        [2 + num_M + EDGE_FEAT_DIM, 200, 200],
        dtype=torch.float64,
        device=device_num,
    )
    antenna_channel = torch.tensor(
        [2 * num_ant_per_chain + num_M + EDGE_FEAT_DIM, 200, 200],
        dtype=torch.float64,
        device=device_num,
    )
    digital_channel = torch.tensor(
        [2 + 2 * num_M + 2 * rf_max, 200, 200],
        dtype=torch.float64,
        device=device_num,
    )
    return user_channel, antenna_channel, digital_channel


class AggAttention(nn.Module):
    def __init__(self, pseudo_dim=EDGE_FEAT_DIM, hid_dim=32):
        super().__init__()
        d = int(hid_dim)
        self.Wq = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.Wk = Lin(int(pseudo_dim), d, bias=False).double().to(device=device_num)
        self.scale = d ** -0.5
        self.log_tau = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))
        self.mix_logit = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))

    def _tau(self):
        return torch.exp(torch.clamp(self.log_tau, min=-4.0, max=4.0)).clamp(min=0.15, max=20.0)

    def scores(self, edge_feat):
        Q = self.Wq(edge_feat)
        K = self.Wk(edge_feat)
        return (Q * K).sum(dim=-1) * self.scale

    def pool_c_over_user(self, C, edge_feat):
        sum_out = C.sum(dim=1)
        s = self.scores(edge_feat)
        tau = self._tau().to(dtype=s.dtype, device=s.device)
        w = Fnn.softmax(s / tau, dim=1)
        attn_out = (w.unsqueeze(-1) * C).sum(dim=1)
        alpha = torch.sigmoid(self.mix_logit).to(dtype=attn_out.dtype, device=attn_out.device)
        return alpha * attn_out + (1.0 - alpha) * sum_out


class UserUserAttention(nn.Module):
    """Aggregate per-user RF summaries s_j with attention; values are s_j (no W_v)."""

    def __init__(self, feat_dim, hid_dim=32):
        super().__init__()
        d = int(hid_dim)
        self.Wq = Lin(int(feat_dim), d, bias=False).double().to(device=device_num)
        self.Wk = Lin(int(feat_dim), d, bias=False).double().to(device=device_num)
        self.scale = d ** -0.5
        self.log_tau = nn.Parameter(torch.zeros((), dtype=torch.float64, device=device_num))

    def _tau(self):
        return torch.exp(torch.clamp(self.log_tau, min=-4.0, max=4.0)).clamp(min=0.15, max=20.0)

    def forward(self, s):
        q = self.Wq(s)
        k = self.Wk(s)
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        tau = self._tau().to(dtype=scores.dtype, device=scores.device)
        w = Fnn.softmax(scores / tau, dim=2)
        return torch.bmm(w, s)


def _channel_dims(channels):
    if isinstance(channels, torch.Tensor):
        return [int(x) for x in channels.tolist()]
    return [int(x) for x in channels]


def MLP(channels, batch_norm=True):
    dims = _channel_dims(channels)
    return Seq(
        *[
            Seq(
                Lin(dims[i - 1], dims[i]).double().to(device=device_num),
                ReLU().double().to(device=device_num),
            )
            for i in range(1, len(dims))
        ]
    )


class User_message_generate(nn.Module):
    def __init__(self, num_ant_per_chain, user_channel, num_M, operation='mean'):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.user_channel = _channel_dims(user_channel)
        self.mlp = MLP(user_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(self.user_channel[-1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, H=None, edge_feat=None, edge_ctx=None, agg=None, w_m2k=None):
        batch_size, num_user = B.shape[0], B.shape[2]
        num_rf = B.shape[1]
        apc = self.num_ant_per_chain

        if w_m2k is not None:
            B_norm = (
                B.permute(0, 2, 1, 3)
                * w_m2k.unsqueeze(-1).to(dtype=B.dtype, device=B.device)
            ).sum(dim=2)
        else:
            B_norm = torch.sum(B, dim=1)

        if edge_feat is not None:
            edge_feat = edge_feat.to(dtype=D.dtype, device=D.device)
            D_exp = D.unsqueeze(2).expand(batch_size, num_user, num_rf, 2).permute(1, 2, 0, 3).reshape(
                num_user * num_rf * batch_size, 2
            )
            B_exp = B_norm.unsqueeze(2).expand(batch_size, num_user, num_rf, self.num_M).permute(1, 2, 0, 3).reshape(
                num_user * num_rf * batch_size, self.num_M
            )
            edge_exp = edge_feat.permute(1, 2, 0, 3).reshape(
                num_user * num_rf * batch_size, EDGE_FEAT_DIM
            )
            data_input = torch.cat([D_exp, B_exp, edge_exp], dim=1)
            data_output = self.mlp(data_input)
            return data_output.view(num_user, num_rf, batch_size, self.num_M).permute(2, 0, 1, 3)

        if H is None:
            raise ValueError("User_message_generate requires H when edge_feat is not provided.")

        num_ant_2 = H.size(2)
        num_ant = int(num_ant_2 / 2)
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
        self.antenna_channel = _channel_dims(antenna_channel)
        self.mlp = MLP(antenna_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(self.antenna_channel[-1], num_M).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, C, F, H=None, edge_feat=None, edge_ctx=None, agg=None, w_k2m=None):
        batch_size = C.shape[0]
        num_user = C.shape[1]
        num_rf = F.shape[2]
        apc = self.num_ant_per_chain

        if w_k2m is not None:
            w = w_k2m.to(dtype=C.dtype, device=C.device).unsqueeze(-1)
            C_norm = (C.permute(0, 2, 1, 3) * w).sum(dim=2)
        elif agg is not None and edge_ctx is not None:
            C_norm = agg.pool_c_over_user(C, edge_ctx)
        else:
            C_norm = torch.sum(C, dim=1)

        F_blk = F.permute(0, 2, 1).unsqueeze(2).expand(batch_size, num_rf, num_user, 2 * apc)
        C_blk = C_norm.unsqueeze(2).expand(batch_size, num_rf, num_user, self.num_M)
        F_sn = F_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, 2 * apc)
        C_sn = C_blk.permute(1, 2, 0, 3).reshape(num_rf * num_user * batch_size, self.num_M)

        if edge_feat is not None:
            edge_feat = edge_feat.to(dtype=F.dtype, device=F.device)
            edge_sn = edge_feat.permute(2, 1, 0, 3).reshape(
                num_rf * num_user * batch_size, EDGE_FEAT_DIM
            )
            data_input = torch.cat([F_sn, C_sn, edge_sn], dim=1)
            data_output = self.mlp(data_input)
            return data_output.view(num_rf, num_user, batch_size, self.num_M).permute(2, 0, 1, 3)

        if H is None:
            raise ValueError("Antenna_message_generate requires H when edge_feat is not provided.")

        num_ant_2 = H.size(2)
        num_ant = int(num_ant_2 / 2)
        H_r = H[:, :, :num_ant].reshape(batch_size, num_user, num_rf, apc)
        H_i = H[:, :, num_ant:num_ant_2].reshape(batch_size, num_user, num_rf, apc)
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
        self.analogue_channel = _channel_dims(analogue_channel)
        self.mlp = MLP(analogue_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(self.analogue_channel[-1], 2 * num_ant_per_chain).double().to(device=device_num),
                    Tanh().double().to(device=device_num),
                ),
            ]
        )
        self.weight_1 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.weight_1.data.fill_(1.0)

    def forward(self, C, F, F_0, edge_ctx=None, agg=None, w_k2m=None):
        batch_size = C.shape[0]
        num_rf = C.shape[2]

        if w_k2m is not None:
            w = w_k2m.to(dtype=C.dtype, device=C.device).unsqueeze(-1)
            C_norm = (C.permute(0, 2, 1, 3) * w).sum(dim=2)
        elif agg is not None and edge_ctx is not None:
            C_norm = agg.pool_c_over_user(C, edge_ctx)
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
    def __init__(
        self,
        digital_channel,
        num_M,
        operation='mean',
        user_user_attn=None,
        rf_max=8,
        use_digital_residual=True,
    ):
        super().__init__()
        self.num_M = num_M
        self.rf_max = int(rf_max)
        self.digital_channel = _channel_dims(digital_channel)
        self.user_user_attn = user_user_attn
        self.use_digital_residual = bool(use_digital_residual)
        self.mlp = MLP(digital_channel)
        self.mlp = Seq(
            *[
                self.mlp,
                Seq(
                    Lin(self.digital_channel[-1], 2).double().to(device=device_num),
                    Sigmoid().double().to(device=device_num),
                ),
            ]
        )

    def forward(self, D, B, P_pow_normalized, D_0, heff_rows=None, w_m2k=None):
        batch_size = B.shape[0]
        num_user = B.shape[2]

        if w_m2k is not None:
            B_kr = B.permute(0, 2, 1, 3)
            w = w_m2k.unsqueeze(-1).to(dtype=B_kr.dtype, device=B_kr.device)
            B_norm = (w * B_kr).sum(dim=2)
        else:
            B_norm = torch.sum(B, dim=1)

        feat_parts = [D, B_norm]
        if self.user_user_attn is not None:
            feat_parts.append(self.user_user_attn(B_norm))
        if heff_rows is not None:
            feat_parts.append(heff_rows.to(dtype=D.dtype, device=D.device))
        feat = torch.cat(feat_parts, dim=-1)

        data_input = feat.reshape(batch_size * num_user, self.digital_channel[0])
        dat_output = self.mlp(data_input)
        D_temp = dat_output.view(batch_size, num_user, 2)

        if self.use_digital_residual:
            D0 = D_0.to(dtype=D_temp.dtype, device=D_temp.device)
            X = D_temp + D0
        else:
            X = D_temp

        D_sum = torch.sum(X, dim=1, keepdim=True).clamp_min(1e-30)
        D_out = X / D_sum

        pn = P_pow_normalized
        if not isinstance(pn, torch.Tensor):
            pn = torch.as_tensor(pn, dtype=D_out.dtype, device=D_out.device)
        else:
            pn = pn.to(dtype=D_out.dtype, device=D_out.device)
        if pn.ndim == 0 or pn.numel() == 1:
            D_out = D_out * pn
        elif pn.dim() == 1 and pn.shape[0] == batch_size:
            D_out = D_out * pn.view(batch_size, 1, 1)
        else:
            while pn.dim() < D_out.dim():
                pn = pn.unsqueeze(-1)
            D_out = D_out * pn
        return D_out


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
        self.user_channel = _channel_dims(channel[0, :])
        self.antenna_channel = _channel_dims(channel[1, :])
        self.analogue_channel = _channel_dims(channel[2, :])
        self.digital_channel = _channel_dims(channel[3, :])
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


class AblationExpertBackbone(nn.Module):
    """
    Unified expert backbone for ablation studies.

    Baseline (all flags off): EdgeEmbedAttention + full H in MLP + D_0 residual.
    Individual new modules can be toggled via constructor kwargs.
    """

    def __init__(
        self,
        num_ant_per_chain,
        num_M,
        num_iter,
        P_pow,
        channel,
        rf_max=8,
        edge_dim=64,
        use_beamspace_edge_feat=False,
        use_user_user_attn=False,
        use_digital_residual=True,
    ):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.rf_max = int(rf_max)
        self.use_beamspace_edge_feat = bool(use_beamspace_edge_feat)
        self.use_user_user_attn = bool(use_user_user_attn)
        self.use_digital_residual = bool(use_digital_residual)

        self.analogue_channel = _channel_dims(channel[2, :])
        if self.use_beamspace_edge_feat:
            user_channel, antenna_channel, _ = _attention_channel_sizes(
                num_ant_per_chain, num_M, self.rf_max
            )
            self.user_channel = _channel_dims(user_channel)
            self.antenna_channel = _channel_dims(antenna_channel)
        else:
            self.user_channel = _channel_dims(channel[0, :])
            self.antenna_channel = _channel_dims(channel[1, :])
            self.edge_attn = EdgeEmbedAttention(num_M, num_ant_per_chain, edge_dim=edge_dim)

        digital_channel = _digital_channel_sizes(
            num_M,
            self.rf_max,
            self.use_user_user_attn,
            self.use_beamspace_edge_feat,
        )
        self.digital_channel = _channel_dims(digital_channel)

        self.agg_attn = AggAttention(pseudo_dim=EDGE_FEAT_DIM, hid_dim=32) if self.use_beamspace_edge_feat else None
        self.user_user_attn = (
            UserUserAttention(feat_dim=num_M, hid_dim=32) if self.use_user_user_attn else None
        )
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(
            self.digital_channel,
            num_M,
            user_user_attn=self.user_user_attn,
            rf_max=self.rf_max,
            use_digital_residual=self.use_digital_residual,
        )

    def ablation_summary(self):
        return (
            f"beamspace_edge={self.use_beamspace_edge_feat}, "
            f"user_user_agg={self.use_user_user_attn}, "
            f"digital_residual={self.use_digital_residual}"
        )

    def forward(self, H, F_1, num_rf, P_pow=None):
        batch_size, num_user, num_ant_2 = H.shape
        num_ant = int(num_ant_2 / 2)
        apc = self.num_ant_per_chain
        P = float(self.P_pow if P_pow is None else P_pow)
        Rf = int(num_rf)
        dev = H.device

        D = (P / (num_user * self.num_ant_per_chain)) * torch.ones(
            [batch_size, num_user, 2], dtype=torch.float64, device=dev
        )
        D_0 = D
        F_init = torch.stack([F_1[:, nr * apc: (nr + 1) * apc, nr] for nr in range(Rf)], dim=2)
        F = torch.cat([F_init.real, F_init.imag], dim=1)
        F_0 = F
        B = torch.randn([batch_size, Rf, num_user, self.num_M], dtype=torch.float64, device=dev)
        Rate_iter = torch.zeros([batch_size, 2, self.num_iter], dtype=torch.float64, device=dev)

        U = torch.zeros(batch_size, num_user, self.num_M, dtype=torch.float64, device=dev)
        R_st = torch.zeros(batch_size, Rf, self.num_M, dtype=torch.float64, device=dev)

        for ni in np.arange(0, self.num_iter):
            if self.use_beamspace_edge_feat:
                edge_feat = beamspace_edge_feat(H, F, apc, Rf)
                C = self.C_func(D, B, edge_feat=edge_feat)
                F = self.F_func(C, F, F_0, edge_ctx=edge_feat, agg=self.agg_attn)
                Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
                Rate_iter[:, 0, ni] = Rate_1.squeeze()
                B = self.B_func(C, F, edge_feat=edge_feat, edge_ctx=edge_feat, agg=self.agg_attn)
                edge_feat_d = beamspace_edge_feat(H, F, apc, Rf)
                heff_rows = heff_user_rows_from_edge_feat(edge_feat_d, self.rf_max)
                D = self.D_func(
                    D,
                    B,
                    P / self.num_ant_per_chain,
                    D_0,
                    heff_rows=heff_rows,
                )
            else:
                wm, wr, U, R_st = self.edge_attn(U, R_st, H, Rf)
                wm_t = wm.to(dtype=B.dtype, device=B.device)
                wr_t = wr.to(dtype=B.dtype, device=B.device)
                C = self.C_func(D, B, H, w_m2k=wm_t)
                F = self.F_func(C, F, F_0, w_k2m=wr_t)
                Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
                Rate_iter[:, 0, ni] = Rate_1.squeeze()
                B = self.B_func(C, F, H, w_k2m=wr_t)
                D = self.D_func(
                    D,
                    B,
                    P / self.num_ant_per_chain,
                    D_0,
                    w_m2k=wm_t,
                )

            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()

        return F_2, V, Rate_iter, D


class AttentionExpertBackbone(nn.Module):
    """BGNN expert with beamspace edge features, RF->User attention, and user-user D update."""

    def __init__(self, num_ant_per_chain, num_M, num_iter, P_pow, channel, rf_max=8):
        super().__init__()
        self.num_ant_per_chain = num_ant_per_chain
        self.num_M = num_M
        self.P_pow = P_pow
        self.num_iter = num_iter
        self.rf_max = int(rf_max)
        self.analogue_channel = _channel_dims(channel[2, :])
        user_channel, antenna_channel, digital_channel = _attention_channel_sizes(
            num_ant_per_chain, num_M, self.rf_max
        )
        self.user_channel = _channel_dims(user_channel)
        self.antenna_channel = _channel_dims(antenna_channel)
        self.digital_channel = _channel_dims(digital_channel)
        self.agg_attn = AggAttention(pseudo_dim=EDGE_FEAT_DIM, hid_dim=32)
        self.user_user_attn = UserUserAttention(feat_dim=num_M, hid_dim=32)
        self.C_func = User_message_generate(self.num_ant_per_chain, self.user_channel, num_M)
        self.B_func = Antenna_message_generate(self.num_ant_per_chain, self.antenna_channel, num_M)
        self.F_func = Analogue_update(num_ant_per_chain, self.analogue_channel, num_M)
        self.D_func = Digital_update(
            self.digital_channel,
            num_M,
            user_user_attn=self.user_user_attn,
            rf_max=self.rf_max,
            use_digital_residual=False,
        )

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

        for ni in np.arange(0, self.num_iter):
            edge_feat = beamspace_edge_feat(H, F, apc, Rf)
            C = self.C_func(D, B, edge_feat=edge_feat)
            F = self.F_func(C, F, F_0, edge_ctx=edge_feat, agg=self.agg_attn)
            Rate_1 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)[2]
            Rate_iter[:, 0, ni] = Rate_1.squeeze()
            B = self.B_func(C, F, edge_feat=edge_feat, edge_ctx=edge_feat, agg=self.agg_attn)
            edge_feat_d = beamspace_edge_feat(H, F, apc, Rf)
            heff_rows = heff_user_rows_from_edge_feat(edge_feat_d, self.rf_max)
            D = self.D_func(D, B, P / self.num_ant_per_chain, D_0, heff_rows=heff_rows)
            F_2, V, Rate_2 = Sum_rate_cal(H, F, D, self.num_ant_per_chain, num_ant, num_ant_2)
            Rate_iter[:, 1, ni] = Rate_2.squeeze()

        return F_2, V, Rate_iter, D


EXPERT_BACKBONE_REGISTRY = {
    'mlp': MLPExpertBackbone,
    'edge_embed': AblationExpertBackbone,
    'ablation': AblationExpertBackbone,
    'attention': AttentionExpertBackbone,
}

# Baseline = old EdgeEmbedAttention; each key enables ONE new module for ablation.
ABLATION_PRESETS = {
    'baseline': {
        'use_beamspace_edge_feat': False,
        'use_user_user_attn': False,
        'use_digital_residual': True,
    },
    'no_residual': {
        'use_beamspace_edge_feat': False,
        'use_user_user_attn': False,
        'use_digital_residual': False,
    },
    'user_user_agg': {
        'use_beamspace_edge_feat': False,
        'use_user_user_attn': True,
        'use_digital_residual': True,
    },
    'beamspace_edge': {
        'use_beamspace_edge_feat': True,
        'use_user_user_attn': False,
        'use_digital_residual': True,
    },
    'all_new': {
        'use_beamspace_edge_feat': True,
        'use_user_user_attn': True,
        'use_digital_residual': False,
    },
}


def resolve_ablation_config(mode='baseline'):
    if mode not in ABLATION_PRESETS:
        raise ValueError(
            f"Unknown ablation mode={mode!r}; choose from {list(ABLATION_PRESETS)}"
        )
    return dict(ABLATION_PRESETS[mode])


def ablation_run_tag(mode='baseline'):
    tags = {
        'baseline': 'Abl-Baseline',
        'no_residual': 'Abl-NoResidual',
        'user_user_agg': 'Abl-UserUserAgg',
        'beamspace_edge': 'Abl-BeamspaceEdge',
        'all_new': 'Abl-AllNew',
    }
    return tags.get(mode, f'Abl-{mode}')


def resolve_expert_backbone(name):
    if name == 'attention_adapter' and name not in EXPERT_BACKBONE_REGISTRY:
        from attention_adapter_backbone import AttentionAdapterExpertBackbone

        EXPERT_BACKBONE_REGISTRY[name] = AttentionAdapterExpertBackbone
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
