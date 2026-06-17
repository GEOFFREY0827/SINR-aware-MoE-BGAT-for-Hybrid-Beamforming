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

# MoE expert backbone: 'attention' = AttentionExpertBackbone, 'mlp' = MLPExpertBackbone
EXPERT_BACKBONE = 'attention'


# 随机图训练：显式传入 user_range / rf_range（每�?mini-batch 采样 K、RF�?
RUN_TAG = 'Baseline'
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

num_Epoch, num_batch, batch_size = 100, 100, 32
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
# �?50 �?epoch 仅做�?expert 预热，之后再打开 MoE 路由
MOE_WARMUP_EPOCHS = 50
P_pow = 10**(SNR/10)
num_cl, num_ray,  = 5, 2

# router 解冻后，用训练 sum-rate 微调；验证 sum-rate 负责 save best / early stop
ROUTER_FINETUNE_EPOCHS = 20
ROUTER_FINETUNE_LR = 1e-4
ROUTER_FINETUNE_TEMPERATURE = 2.0
ROUTER_FINETUNE_PATIENCE = None

# Stage 5: 联合微调 router + experts，用真实 sum-rate 同时调路由边界和两个专家
JOINT_FINETUNE_EPOCHS = 20
JOINT_FINETUNE_LR = 1e-4            # expert 学习率，联合阶段调小以免破坏已训练专家
JOINT_FINETUNE_ROUTER_LR = 5e-5    # router 学习率，比 expert 再小，路由边界缓慢移动
JOINT_FINETUNE_PATIENCE = None
JOINT_FINETUNE_TEMPERATURE = 1.5   # >1 让 softmax 更平滑，STE 回传到 router 的梯度更稳
JOINT_MOE_BALANCE_WEIGHT = 0.0     # 若发现路由塌缩到单一 expert，设 0.01 左右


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
DNN = build_moe_bgat(
    num_ant_per_chain,
    num_M,
    num_iter,
    P_pow,
    hidden_channel,
    expert_backbone=EXPERT_BACKBONE,
    user_range=USER_RANGE,
    rf_range=RF_RANGE,
    snr_db_range=SNR_DB_RANGE,
    moe_warmup_epochs=MOE_WARMUP_EPOCHS,
).to(device=device_num)
# hidden_channel = hidden_channel_generate_ZF(num_ant_per_chain, num_M).to(device=device_num)
# DNN = BiGraph_net_ZF(num_ant_per_chain, num_M, num_iter, P_pow, hidden_channel).to(device=device_num)
# hidden_channel = hidden_channel_generate_CNN(num_ant_per_chain, num_M).to(device=device_num)
# loss_all = Update_Various_User(DNN, num_Epoch, num_batch, batch_size, num_user, num_ant, num_rf, SNR, num_iter)

base_epochs = min(int(MOE_WARMUP_EPOCHS), int(num_Epoch))
# expert_epochs = max(0, int(num_Epoch) - base_epochs)
expert_epochs = max(0, 100)

DNN.disable_moe()
DNN.use_router_supervision = False
DNN.force_paper_label_routing = False

current_best_metric = float("-inf")

loss_base, current_best_metric = Update(
    DNN,
    base_epochs,
    num_batch,
    batch_size,
    SNR,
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
    moe_balance_weight=0.0,
    moe_partition_weight=0.0,
    router_supervised_weight=0.0,
    save_best_val=SAVE_BEST_VAL,
    early_stop_patience=EARLY_STOP_PATIENCE,
    control_moe_by_epoch=True,
    best_metric=current_best_metric
)

DNN.enable_moe()

Pretrain_Router(
    DNN,
    num_epochs=50,
    num_batches=100,
    batch_size=256,
    user_range=USER_RANGE,
    rf_range=RF_RANGE,
    snr_db_range=SNR_DB_RANGE,
    lr=1e-3,
)

for p in DNN.router.parameters():
    p.requires_grad_(False)

DNN.use_router_supervision = False
DNN.force_paper_label_routing = False
DNN.enable_moe()

if expert_epochs > 0:
    loss_experts, current_best_metric = Update(
        DNN,
        expert_epochs,
        num_batch,
        batch_size,
        SNR,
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
        moe_balance_weight=0.0,
        moe_partition_weight=0.0,
        router_supervised_weight=0.0,
        save_best_val=SAVE_BEST_VAL,
        early_stop_patience=EARLY_STOP_PATIENCE,
        control_moe_by_epoch=False,
        lr=1e-3,
        train_loss_mode="iter",
        best_metric=current_best_metric
    )
else:
    loss_experts = None

# ============================================================
# Stage 4: unfreeze router, fine-tune router by true sum-rate
# ============================================================

if ROUTER_FINETUNE_EPOCHS > 0:
    print("\n========== Router Sum-Rate Fine-Tuning ==========")

    # 重要：不要 disable_moe()，否则再次 enable_moe() 可能把 expert1 重置成 expert0
    DNN.enable_moe()
    DNN.use_router_supervision = False
    DNN.force_paper_label_routing = False

    # 冻结两个专家，只微调 router。
    # 这一步的目的：判断理论分区初始化后，router 能不能根据真实 sum-rate 自己修正边界。
    for p in DNN.parameters():
        p.requires_grad_(False)

    for p in DNN.router.parameters():
        p.requires_grad_(True)

    # temperature 只影响 softmax 梯度平滑度；argmax 路由的前向选择不变。
    # 预训练后 router 可能太 confident，设大一点可以避免梯度太小。
    DNN.router.temperature = float(ROUTER_FINETUNE_TEMPERATURE)

    loss_router_ft, current_best_metric = Update(
        DNN,
        ROUTER_FINETUNE_EPOCHS,
        num_batch,
        batch_size,
        SNR,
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

        # fine-tune router 时不要再拉回 paper label
        moe_balance_weight=0.0,
        moe_partition_weight=0.0,
        router_supervised_weight=0.0,

        # 验证 sum-rate 用于保存 best router
        save_best_val=SAVE_BEST_VAL,
        early_stop_patience=ROUTER_FINETUNE_PATIENCE,

        # 已经手动 enable_moe，不要再按 epoch 控制
        control_moe_by_epoch=False,

        # 关键：直接用最终真实 sum-rate 微调 router
        train_loss_mode="final_sum_rate",

        # 只有 router 参数 requires_grad=True，所以这里实际只更新 router
        lr=ROUTER_FINETUNE_LR,
        router_lr=ROUTER_FINETUNE_LR,

        best_metric=current_best_metric
    )

    # 推理/测试时恢复 temperature=1
    DNN.router.temperature = 1.0

    # 如果后面还要继续全模型训练，可以重新解冻；如果只是测试，可以不解冻
    for p in DNN.parameters():
        p.requires_grad_(True)

else:
    loss_router_ft = None

# ============================================================
# Stage 5: Joint Router + Expert Fine-Tuning (true sum-rate)
# ============================================================
if JOINT_FINETUNE_EPOCHS > 0:
    print("\n========== Joint Router + Expert Fine-Tuning ==========")

    # 已经 enable，不要 disable 再 enable（否则 expert1 会被 expert0 覆盖）
    DNN.enable_moe()
    DNN.use_router_supervision = False
    DNN.force_paper_label_routing = False

    # 解冻全部参数：两个 expert + router 一起更新
    for p in DNN.parameters():
        p.requires_grad_(True)

    # 平滑 router 梯度；前向仍是 STE 硬路由
    DNN.router.temperature = float(JOINT_FINETUNE_TEMPERATURE)

    loss_joint, current_best_metric = Update(
        DNN,
        JOINT_FINETUNE_EPOCHS,
        num_batch,
        batch_size,
        SNR,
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

        # 联合阶段：true sum-rate 直接驱动，不再回拉 paper label / partition
        moe_balance_weight=JOINT_MOE_BALANCE_WEIGHT,
        moe_partition_weight=0.0,
        router_supervised_weight=0.0,

        save_best_val=SAVE_BEST_VAL,
        early_stop_patience=JOINT_FINETUNE_PATIENCE,

        # 已手动 enable_moe，不按 epoch 控制
        control_moe_by_epoch=False,

        # 直接最大化最终 sum-rate
        train_loss_mode="final_sum_rate",

        # expert 与 router 用不同学习率（依赖 Update 里已有的 router_lr 参数组逻辑）
        lr=JOINT_FINETUNE_LR,
        router_lr=JOINT_FINETUNE_ROUTER_LR,

        best_metric=current_best_metric,
    )

    DNN.router.temperature = 1.0
else:
    loss_joint = None

loss_list = [loss_base]

if loss_experts is not None:
    loss_list.append(loss_experts)

if loss_router_ft is not None:
    loss_list.append(loss_router_ft)

if loss_joint is not None:
    loss_list.append(loss_joint)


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
