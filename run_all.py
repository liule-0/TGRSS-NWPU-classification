#!/usr/bin/env python
"""
NWPU-RESISC45 遥感场景分类 — 全流程统一入口

用法：
    python run_all.py                  # 查看帮助
    python run_all.py --help

    # 完整流程
    python run_all.py all

    # 分步执行
    python run_all.py prepare                                          # Step 1: 数据准备
    python run_all.py train-cnn                                        # Step 2: 训练 CNN
    python run_all.py train-vit                                        # Step 3: 训练 ViT
    python run_all.py challenges                                       # Step 4: 生成挑战数据
    python run_all.py compare-all                                      # Step 5: 全部对比实验
    python run_all.py train-compare                                    # Step 6: 主对比实验

    # 数据挑战实验
    python run_all.py challenges                                       # 生成挑战数据
    python run_all.py compare-imbalance                                # 类别不平衡对比
    python run_all.py compare-noise                                    # 噪声标注对比

    # 可视化产出
    python run_all.py visualize                                        # 评估+混淆矩阵+错误案例
    python run_all.py samples                                          # 数据集样本展示
    python run_all.py arch                                             # 网络结构图
    python run_all.py curves                                           # 训练曲线图

    # 创新产出
    python run_all.py train-cbam                                       # 训练 CNN+CBAM 混合架构
    python run_all.py gradcam                                          # Grad-CAM 可解释性分析

    # 启动 Web 服务
    python run_all.py serve --port 5000
"""
import os
import sys
import subprocess
import argparse

_PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))


def _run_script(script_rel, *args, **kwargs):
    """运行指定脚本（自动处理路径和 Python 环境）"""
    script_path = os.path.join(_PROJ_ROOT, script_rel)
    if not os.path.exists(script_path):
        print(f"[ERROR] 脚本不存在: {script_path}")
        return False
    cmd = [sys.executable, script_path] + list(args)
    print(f"[RUN] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=_PROJ_ROOT, **kwargs)
    if result.returncode != 0:
        print(f"[FAIL] 返回码 {result.returncode}")
        return False
    return True


def cmd_prepare(args):
    """[1] 数据准备：NWPU 图像文件夹 → 分类标签格式"""
    return _run_script("scripts/prepare_data_nwpu.py")


def cmd_challenges(args):
    """[2] 生成数据挑战：类别不平衡 + 噪声标注"""
    return _run_script("scripts/add_challenges.py")


def cmd_train_cnn(args):
    """[3] 训练 CustomCNN"""
    cmd_args = []
    if args.epochs: cmd_args += ["--epochs", str(args.epochs)]
    if args.subset: cmd_args += ["--subset", str(args.subset)]
    if args.residual: cmd_args += ["--residual"]
    if args.no_norm: cmd_args += ["--no-norm"]
    return _run_script("scripts/train_cnn_nwpu.py", *cmd_args)


def cmd_train_vit(args):
    """[4] 训练 VisionTransformer"""
    cmd_args = []
    if args.epochs: cmd_args += ["--epochs", str(args.epochs)]
    if args.subset: cmd_args += ["--subset", str(args.subset)]
    return _run_script("scripts/train_vit_nwpu.py", *cmd_args)


def cmd_compare_residual(args):
    """[5] 残差连接对比实验"""
    return _run_script("scripts/experiments/compare_residual.py")


def cmd_compare_norm(args):
    """[6] 归一化对比实验"""
    return _run_script("scripts/experiments/compare_normalization.py")


def cmd_compare_scheduler(args):
    """[7] 学习率调度器对比实验"""
    return _run_script("scripts/experiments/compare_schedulers.py")


def cmd_compare_imbalance(args):
    """[8] 类别不平衡对比实验"""
    return _run_script("scripts/experiments/compare_imbalance.py")


def cmd_compare_noise(args):
    """[9] 噪声标注对比实验"""
    return _run_script("scripts/experiments/compare_noise.py")


def cmd_compare_all(args):
    """[10] 运行全部对比实验"""
    ok = True
    ok &= cmd_compare_residual(args)
    ok &= cmd_compare_norm(args)
    ok &= cmd_compare_scheduler(args)
    ok &= cmd_compare_imbalance(args)
    ok &= cmd_compare_noise(args)
    return ok


def cmd_train_compare(args):
    """[11] 主对比实验：CNN vs ViT"""
    return _run_script("scripts/experiments/train_compare.py")


def cmd_train_cbam(args):
    """[12] 训练 CNN+CBAM 混合架构"""
    cmd_args = []
    if args.epochs: cmd_args += ["--epochs", str(args.epochs)]
    return _run_script("scripts/train_cbam_nwpu.py", *cmd_args)


def cmd_train_lstm(args):
    """[13] 训练 CNN+LSTM 混合架构"""
    cmd_args = []
    if args.epochs: cmd_args += ["--epochs", str(args.epochs)]
    return _run_script("scripts/train_lstm_nwpu.py", *cmd_args)


def cmd_gradcam(args):
    """[14] Grad-CAM 可解释性分析"""
    return _run_script("scripts/visualize/gradcam.py")


def cmd_visualize(args):
    """[14] 模型评估 + 可视化"""
    return _run_script("scripts/visualize/evaluate.py")


def cmd_samples(args):
    """[15] 数据集样本展示"""
    return _run_script("scripts/visualize/plot_samples.py")


def cmd_arch(args):
    """[16] 网络结构图"""
    return _run_script("scripts/visualize/plot_arch.py")


def cmd_curves(args):
    """[17] 训练曲线图"""
    return _run_script("scripts/visualize/plot_curves.py")


def cmd_serve(args):
    """[18] 启动 Flask Web 服务"""
    cmd_args = []
    if args.port: cmd_args += ["--port", str(args.port)]
    if args.device: cmd_args += ["--device", args.device]
    return _run_script("web/app.py", *cmd_args)


def cmd_all(args):
    """[ALL] 运行完整流程"""
    print("=" * 60)
    print("  NWPU-RESISC45 — 全流程")
    print("=" * 60)
    ok = True
    ok &= cmd_prepare(args)
    ok &= cmd_challenges(args)
    ok &= cmd_train_cnn(args)
    ok &= cmd_train_vit(args)
    ok &= cmd_compare_all(args)
    ok &= cmd_train_compare(args)
    if ok:
        print("=" * 60)
        print("  [OK] 全流程完成！")
        print("=" * 60)
    else:
        print("=" * 60)
        print("  [FAIL] 部分步骤失败，请查看上方日志")
        print("=" * 60)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description="NWPU-RESISC45 — 全流程工具")

    sub = parser.add_subparsers(dest="command", metavar="命令")

    # 分步命令
    p_prepare = sub.add_parser("prepare", help="1. 数据准备")

    p_chal = sub.add_parser("challenges", help="2. 生成挑战数据")

    p_cnn = sub.add_parser("train-cnn", help="3. 训练 CNN")
    p_cnn.add_argument("--epochs", type=int, default=50)
    p_cnn.add_argument("--subset", type=int, default=0)
    p_cnn.add_argument("--residual", action="store_true")
    p_cnn.add_argument("--no-norm", action="store_true")

    p_vit = sub.add_parser("train-vit", help="4. 训练 ViT")
    p_vit.add_argument("--epochs", type=int, default=50)
    p_vit.add_argument("--subset", type=int, default=0)

    p_res = sub.add_parser("compare-residual", help="5. 残差对比")
    p_norm = sub.add_parser("compare-norm", help="6. 归一化对比")
    p_sch = sub.add_parser("compare-scheduler", help="7. 调度器对比")
    p_imb = sub.add_parser("compare-imbalance", help="8. 不平衡对比")
    p_noi = sub.add_parser("compare-noise", help="9. 噪声标注对比")

    p_cmp = sub.add_parser("compare-all", help="10. 全部对比实验")

    p_main = sub.add_parser("train-compare", help="11. 主对比实验")

    p_cbam = sub.add_parser("train-cbam", help="12. 训练 CNN+CBAM 混合架构")
    p_cbam.add_argument("--epochs", type=int, default=50)

    p_lstm = sub.add_parser("train-lstm", help="13. 训练 CNN+LSTM 混合架构")
    p_lstm.add_argument("--epochs", type=int, default=50)

    p_gradcam = sub.add_parser("gradcam", help="14. Grad-CAM 可解释性分析")

    p_viz = sub.add_parser("visualize", help="14. 评估 + 可视化")

    p_sam = sub.add_parser("samples", help="15. 数据集样本展示")

    p_arch = sub.add_parser("arch", help="16. 网络结构图")

    p_curves = sub.add_parser("curves", help="17. 训练曲线图")

    p_srv = sub.add_parser("serve", help="18. 启动 Web 服务")
    p_srv.add_argument("--port", type=int, default=5000)
    p_srv.add_argument("--device", default="cpu")

    p_all = sub.add_parser("all", help="A. 完整流程")

    args = parser.parse_args()

    handlers = {
        "prepare": cmd_prepare,
        "challenges": cmd_challenges,
        "train-cnn": cmd_train_cnn,
        "train-vit": cmd_train_vit,
        "compare-residual": cmd_compare_residual,
        "compare-norm": cmd_compare_norm,
        "compare-scheduler": cmd_compare_scheduler,
        "compare-imbalance": cmd_compare_imbalance,
        "compare-noise": cmd_compare_noise,
        "compare-all": cmd_compare_all,
        "train-compare": cmd_train_compare,
        "train-cbam": cmd_train_cbam,
        "train-lstm": cmd_train_lstm,
        "gradcam": cmd_gradcam,
        "visualize": cmd_visualize,
        "samples": cmd_samples,
        "arch": cmd_arch,
        "curves": cmd_curves,
        "serve": cmd_serve,
        "all": cmd_all,
    }

    if args.command is None:
        parser.print_help()
        return 0

    handler = handlers.get(args.command)
    if handler:
        handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
