import numpy as np
import random
import torch
import math
import os
import sys
import atexit
from datetime import datetime
from BGNN_generate_channel import *
from BGNN_global_value import *
from MoE_BGAT import build_moe_bgat
from expert_backbone import resolve_ablation_config, ablation_run_tag
#from BGNN_graph_ZF import *
# from BGNN_graph_CNN import *
from BGNN_Train import *
#from BGNN_train_1 import *
import matplotlib.pyplot as plt
import time
from torch.nn.parallel import DataParallel
# import scipy.io as io

# dir = './BGNN_performance_codebook'
dir = './BGNN_performance'


class _TeeStream:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self._streams:
            stream.flush()


def _enable_file_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'train_{ts}.log')

    log_file = open(log_path, 'a', buffering=1, encoding='utf-8')
    stdout_origin = sys.stdout
    stderr_origin = sys.stderr

    sys.stdout = _TeeStream(stdout_origin, log_file)
    sys.stderr = _TeeStream(stderr_origin, log_file)

    def _restore_streams():
        sys.stdout = stdout_origin
        sys.stderr = stderr_origin
        log_file.close()

    atexit.register(_restore_streams)
    print('Training log file:', log_path)
    return log_path


_enable_file_logging(dir)
device_num = device_num_get()
print("Using device:", device_num)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

# ---------------------------------------------------------------------------
# Branch Att+MLP — 备注：本分支为异构 MoE，expert0 使用 Attention-Adapter (Att)，
# expert1 使用 baseline MLP expert backbone；低 SNR 走 Att，高 SNR 走 MLP。
# ---------------------------------------------------------------------------
# Heterogeneous MoE: low-SNR Attention-Adapter + high-SNR MLP
# ---------------------------------------------------------------------------
HETEROGENEOUS_EXPERTS = True
EXPERT_SPECS = [
    ('attention_adapter', {}),  # expert0: low SNR (paper label Pt <= p_th)
    ('mlp', {}),                # expert1: high SNR (paper label Pt > p_th)
]

# Optional pretrained checkpoints (set path string to load before training)
EXPERT0_PRETRAIN_CKPT = None
EXPERT1_PRETRAIN_CKPT = None

# Ablation interface (homogeneous experts only; ignored when HETEROGENEOUS_EXPERTS=True)
ABLATION_MODE = 'baseline'
TRAINING_STRATEGY = 'new_3phase'
EXPERT_BACKBONE = 'edge_embed'
EXPERT_ABLATION = resolve_ablation_config(ABLATION_MODE)

if HETEROGENEOUS_EXPERTS:
    RUN_TAG = 'Att+MLP'
    if TRAINING_STRATEGY == 'new_3phase':
        RUN_TAG = RUN_TAG + '-MoE3Phase'
else:
    RUN_TAG = ablation_run_tag(ABLATION_MODE)
    if TRAINING_STRATEGY == 'new_3phase':
        RUN_TAG = RUN_TAG + '-MoE3Phase'
    else:
        RUN_TAG = RUN_TAG + '-Legacy'

# Legacy single-expert training
num_Epoch, num_batch, batch_size = 100, 100, 32

# New 3-phase MoE training (only used when TRAINING_STRATEGY='new_3phase')
EXPERT_PRETRAIN_EPOCHS = 100
ROUTER_TRAIN_EPOCHS = 50
JOINT_FINETUNE_EPOCHS = 50

EXPERT_PRETRAIN_LR = 1e-3
ROUTER_TRAIN_LR = 1e-3
JOINT_FINETUNE_LR = 1e-4
JOINT_FINETUNE_ROUTER_LR = 5e-5
JOINT_FINETUNE_TEMPERATURE = 1.5
JOINT_MOE_BALANCE_WEIGHT = 0.0
LEGACY_TRAIN_LR = 1e-3

USER_RANGE = (2, 8)
RF_RANGE = (3, 8)
# 每个验证 SNR 上使用的 mini-batch 数（仅在不使用文献式独立验证集时用于�?epoch MC�?
NUM_VAL_BATCHES = 100
# 文献式验证：训练前一次性生�?N 个独�?(拓扑, H) 样本，与训练 batch 无关；每 epoch �?U_Val，U_Val≥U_Best 则存盘。设�?None 关闭
VAL_NUM_INDEPENDENT_SAMPLES = 5000
# 独立验证集评估时同拓扑拼 batch 大小（加速）
VAL_EVAL_MICROBATCH = 32
# False：每 epoch 验证重新采样信道（蒙特卡洛）。True：固定池（与 VAL_NUM_INDEPENDENT_SAMPLES 二选一优先用后者）
VAL_USE_FIXED_BATCHES = False
VAL_SEED = 42
# 仅当 VAL_USE_FIXED_BATCHES=True 时生效：每若�?epoch 换新�?
VAL_REFRESH_EVERY_EPOCHS = None
# 仅当固定池开启时影响选模�?fixed' 用池内指标；'unbiased' �?epoch 另跑全量重采样做 best/早停
VAL_CHECKPOINT_METRIC = 'fixed'
# >0 �?CHECKPOINT_METRIC �?fixed 时，额外打印一次无偏蒙特卡洛均值（不参与选模），便于对照
VAL_REPORT_UNBIASED_BATCHES = 0
# �?epoch 验证均值做指数平滑�? 关闭）；�?0.85 可减轻尖峰对 best 权重与早停的影响
VAL_METRIC_EMA_DECAY = 0.0
SAVE_BEST_VAL = True
# 验证指标连续若干 epoch 无严格提升则停止；None 表示不早�?
EARLY_STOP_PATIENCE = None
# 验证时在多个 SNR（dB）上分别评估；best 模型以各 SNR 验证均值的算术平均为准（覆�?-10�?0 dB�?
VAL_SNR_DB_LIST = [-10, -5, 0, 5, 10]

# num_Epoch defined above with legacy training block
# num_Epoch, num_batch, batch_size = 2, 2, 8
# 参�?SNR（dB）：构�?DNN 初�?P_pow；若未设 val_snr_db_list 则验证也用该值。多 SNR 训练时常取区间中点�?
SNR = 0
# 每个 mini-batch �?[low, high] dB 上均匀随机；None 表示全程固定�?SNR
SNR_DB_RANGE = (-10, 10)
# 训练�?SNR�?batch' 每个 mini-batch 独立�?SNR（和速率 batch 间极差极大）�?epoch' 每个 epoch 共用一�?SNR（强烈推荐）
TRAIN_SNR_SAMPLING_MODE = 'epoch'
# 随机图：'batch' 每步�?K、RF�?epoch' 每个 epoch 固定一�?K、RF（降低当 epoch 内抖动，但削弱单 epoch 内规模多样性）
TRAIN_GRAPH_SAMPLING_MODE = 'batch'
# �?epoch 平均训练 sum rate 做跨 epoch EMA�? 关闭）；仅影响打�?
TRAIN_RATE_EMA_DECAY = 0.0
# MoE 路由负载均衡损失权重
MOE_BALANCE_WEIGHT = 0.0
# MoE 显式空间分区损失权重：让 router 直接学习�?user/RF/SNR 输入空间切成两块
MOE_PARTITION_WEIGHT = 0.0
# MoE warmup only relevant for new_3phase; legacy keeps MoE disabled
MOE_WARMUP_EPOCHS = 0
P_pow = 10**(SNR/10)
num_cl, num_ray,  = 5, 2

ROUTER_CKPT_TAG = 'Att+MLP' if HETEROGENEOUS_EXPERTS else 'homogeneous'
ROUTER_PRETRAIN_CKPT = os.path.join(
    dir,
    'router_pretrain_%s_K%d-%d_RF%d-%d_SNR%d_%d.pth'
    % (
        ROUTER_CKPT_TAG,
        USER_RANGE[0],
        USER_RANGE[1],
        RF_RANGE[0],
        RF_RANGE[1],
        int(SNR_DB_RANGE[0]),
        int(SNR_DB_RANGE[1]),
    ),
)
RETRAIN_ROUTER = False


torch.cuda.empty_cache()
num_iter = 5
num_ant_per_chain = 4
num_M = num_ant_per_chain * 1

num_user = 4
num_rf = 5
num_ant = num_ant_per_chain * num_rf

codebook = DFT_codebook_generate(num_ant_per_chain).to(device = device_num)

# batch_size_1 = 3000
# temp_channel = channel_generate(batch_size_1, num_user, num_ant, num_cl, num_ray).to(device = device_num)
# F_opt = FD_MMSE_1(temp_channel, P_pow)
# F_RF, F_BB = SSP_Mul_Precoding(F_opt, codebook, num_rf)
# Rate_SSP = torch.mean(Sum_rate(temp_channel, F_RF, F_BB))

# hidden_channel = hidden_channel_generate_1(num_ant_per_chain, num_M).to(device=device_num)
# DNN = BiGraph_net_F_2(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel, codebook).to(device=device_num)
# loss_all = Update_Codebook(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, codebook)
hidden_channel = hidden_channel_generate_1(num_ant_per_chain, num_M).to(device=device_num)

print('Heterogeneous experts:', HETEROGENEOUS_EXPERTS)
if HETEROGENEOUS_EXPERTS:
    print('Expert specs:', EXPERT_SPECS)
else:
    print('Ablation mode (network):', ABLATION_MODE)
    print('Expert ablation config:', EXPERT_ABLATION)
print('Training strategy:', TRAINING_STRATEGY)
print('Run tag:', RUN_TAG)

_build_kwargs = dict(
    user_range=USER_RANGE,
    rf_range=RF_RANGE,
    snr_db_range=SNR_DB_RANGE,
    moe_warmup_epochs=MOE_WARMUP_EPOCHS,
)
if HETEROGENEOUS_EXPERTS:
    DNN = build_moe_bgat(
        num_ant_per_chain,
        num_M,
        num_iter,
        P_pow,
        hidden_channel,
        expert_specs=EXPERT_SPECS,
        **_build_kwargs,
    ).to(device=device_num)
else:
    DNN = build_moe_bgat(
        num_ant_per_chain,
        num_M,
        num_iter,
        P_pow,
        hidden_channel,
        expert_backbone=EXPERT_BACKBONE,
        expert_ablation=EXPERT_ABLATION,
        **_build_kwargs,
    ).to(device=device_num)

if EXPERT0_PRETRAIN_CKPT and os.path.isfile(EXPERT0_PRETRAIN_CKPT):
    DNN.experts[0].load_state_dict(torch.load(EXPERT0_PRETRAIN_CKPT, map_location=device_num))
    print('Loaded expert0 checkpoint:', EXPERT0_PRETRAIN_CKPT)
if EXPERT1_PRETRAIN_CKPT and os.path.isfile(EXPERT1_PRETRAIN_CKPT):
    DNN.experts[1].load_state_dict(torch.load(EXPERT1_PRETRAIN_CKPT, map_location=device_num))
    print('Loaded expert1 checkpoint:', EXPERT1_PRETRAIN_CKPT)

if hasattr(DNN.experts[0], 'ablation_summary'):
    print('Expert0 ablation:', DNN.experts[0].ablation_summary())
if hasattr(DNN.experts[1], 'ablation_summary'):
    print('Expert1 ablation:', DNN.experts[1].ablation_summary())

current_best_metric = float("-inf")
_val_kwargs = dict(
    user_range=USER_RANGE,
    rf_range=RF_RANGE,
    snr_db_range=SNR_DB_RANGE,
    val_snr_db_list=VAL_SNR_DB_LIST,
    num_val_batches=NUM_VAL_BATCHES,
    val_num_independent_samples=VAL_NUM_INDEPENDENT_SAMPLES,
    val_eval_microbatch=VAL_EVAL_MICROBATCH,
    val_use_fixed_batches=VAL_USE_FIXED_BATCHES,
    val_seed=VAL_SEED,
    val_refresh_every_epochs=VAL_REFRESH_EVERY_EPOCHS,
    val_checkpoint_metric=VAL_CHECKPOINT_METRIC,
    val_report_unbiased_batches=VAL_REPORT_UNBIASED_BATCHES,
    val_metric_ema_decay=VAL_METRIC_EMA_DECAY,
    train_snr_sampling_mode=TRAIN_SNR_SAMPLING_MODE,
    train_graph_sampling_mode=TRAIN_GRAPH_SAMPLING_MODE,
    train_rate_ema_decay=TRAIN_RATE_EMA_DECAY,
    save_best_val=SAVE_BEST_VAL,
    early_stop_patience=EARLY_STOP_PATIENCE,
    control_moe_by_epoch=False,
)


def run_legacy_training(dnn, best_metric):
    """Old-style single-expert training (MoE disabled)."""
    print("\n========== Legacy Training (single expert, MoE off) ==========")
    dnn.disable_moe()
    for p in dnn.parameters():
        p.requires_grad_(True)
    return Update(
        dnn,
        num_Epoch,
        num_batch,
        batch_size,
        SNR,
        moe_balance_weight=0.0,
        moe_partition_weight=0.0,
        router_supervised_weight=0.0,
        lr=LEGACY_TRAIN_LR,
        train_loss_mode="iter",
        best_metric=best_metric,
        **_val_kwargs,
    )


def run_new_3phase_training(dnn, best_metric):
    """New MoE pipeline: Expert → Router → Joint."""
    loss_experts = None
    loss_joint = None

    print("\n========== Phase 1: Expert Pretraining (paper-label routing) ==========")
    dnn.enable_moe(sync_experts=False)
    for p in dnn.router.parameters():
        p.requires_grad_(False)
    dnn.use_router_supervision = False
    dnn.force_paper_label_routing = True

    if EXPERT_PRETRAIN_EPOCHS > 0:
        loss_experts, best_metric = Update(
            dnn,
            EXPERT_PRETRAIN_EPOCHS,
            num_batch,
            batch_size,
            SNR,
            moe_balance_weight=0.0,
            moe_partition_weight=0.0,
            router_supervised_weight=0.0,
            lr=EXPERT_PRETRAIN_LR,
            train_loss_mode="iter",
            best_metric=best_metric,
            **_val_kwargs,
        )

    print("\n========== Phase 2: Router Training (rate-based labels) ==========")
    dnn.force_paper_label_routing = False
    dnn.use_router_supervision = False

    if (not RETRAIN_ROUTER) and os.path.isfile(ROUTER_PRETRAIN_CKPT):
        load_router_pretrained(dnn, ROUTER_PRETRAIN_CKPT)
        print("Loaded router checkpoint; skip Phase 2 rate-label training.")
    elif ROUTER_TRAIN_EPOCHS > 0:
        Pretrain_Router_By_Expert_Rates(
            dnn,
            num_epochs=ROUTER_TRAIN_EPOCHS,
            num_batches=num_batch,
            batch_size=batch_size,
            user_range=USER_RANGE,
            rf_range=RF_RANGE,
            snr_db_range=SNR_DB_RANGE,
            num_ant_per_chain=num_ant_per_chain,
            num_cl=num_cl,
            num_ray=num_ray,
            lr=ROUTER_TRAIN_LR,
        )
        save_router_pretrained(
            dnn,
            ROUTER_PRETRAIN_CKPT,
            user_range=USER_RANGE,
            rf_range=RF_RANGE,
            snr_db_range=SNR_DB_RANGE,
        )

    for p in dnn.router.parameters():
        p.requires_grad_(False)

    if JOINT_FINETUNE_EPOCHS > 0:
        print("\n========== Phase 3: Joint Router + Expert Fine-Tuning ==========")
        dnn.enable_moe(sync_experts=False)
        dnn.force_paper_label_routing = False
        dnn.use_router_supervision = False
        for p in dnn.parameters():
            p.requires_grad_(True)
        dnn.router.temperature = float(JOINT_FINETUNE_TEMPERATURE)

        loss_joint, best_metric = Update(
            dnn,
            JOINT_FINETUNE_EPOCHS,
            num_batch,
            batch_size,
            SNR,
            moe_balance_weight=JOINT_MOE_BALANCE_WEIGHT,
            moe_partition_weight=0.0,
            router_supervised_weight=0.0,
            lr=JOINT_FINETUNE_LR,
            router_lr=JOINT_FINETUNE_ROUTER_LR,
            train_loss_mode="final_sum_rate",
            best_metric=best_metric,
            **_val_kwargs,
        )
        dnn.router.temperature = 1.0

    return loss_experts, loss_joint, best_metric


if TRAINING_STRATEGY == 'legacy':
    loss_all, current_best_metric = run_legacy_training(DNN, current_best_metric)
else:
    if TRAINING_STRATEGY != 'new_3phase':
        raise ValueError(
            "TRAINING_STRATEGY must be 'legacy' or 'new_3phase', got %r" % TRAINING_STRATEGY
        )
    loss_experts, loss_joint, current_best_metric = run_new_3phase_training(
        DNN, current_best_metric
    )
    loss_list = []
    if loss_experts is not None:
        loss_list.append(loss_experts)
    if loss_joint is not None:
        loss_list.append(loss_joint)
    if len(loss_list) == 0:
        raise RuntimeError("No training phase was executed; check epoch settings.")
    loss_all = torch.cat(loss_list, dim=0)


# torch.cuda.empty_cache()
# num_iter = 2
# num_user = 4
# num_rf = 5
# num_ant = 40
# num_ant_per_chain = int(num_ant / num_rf)
# num_M = num_ant_per_chain
# hidden_channel = hidden_channel_generate_Nt(num_M).cuda()
# DNN = BiGraph_net_F_Nt(num_rf, num_M, num_iter, P_pow, hidden_channel).cuda()
# loss_all = Update(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, P_pow)
# torch.save(DNN.state_dict(), dir + '/BGNN_F_Nt_numAntennaPerChain_%d_numM_%d_numIter_%d_User_%d_RFChain_%d_Power_%d.pth' % (num_ant_per_chain, num_M, num_iter, num_user, num_rf, P_pow))

loss_epoch = torch.mean(loss_all, dim=1)
n_ep_trained = loss_all.shape[0]
x = torch.linspace(1, n_ep_trained, n_ep_trained)

plt.figure(1)
plt.plot(x, loss_epoch.cpu().detach().numpy(), label='%s BGNN' % RUN_TAG)
plt.xlabel('Epoch number')
plt.ylabel('Sum Rate(bps/Hz)')
plt.legend(loc = 'best')
plt.show()

x = x + 1
