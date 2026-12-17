"""CLI launcher for training individual models or predefined GPU queues."""

from __future__ import annotations

import argparse
from pathlib import Path

from mic3.data import resolve_data_dir
from mic3.training import TrainConfig, train_model


def get_configs() -> dict[str, TrainConfig]:
    sup_path = str(resolve_data_dir() / "supervised_train_1200.npz")
    return {
        # Group A: Architecture & Supervision Ablations (Nominal, non-bowtie {lines, dots, rings})
        "unet_sup": TrainConfig(
            run_name="unet_sup",
            arch="unet",
            mode="supervised",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            sup_dataset_path=sup_path,
            base_ch=32,
        ),
        "unet_phys": TrainConfig(
            run_name="unet_phys",
            arch="unet",
            mode="nominal_phys",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=800,
            base_ch=32,
            hinge_weight=0.002,
            hinge_margin=0.045,
        ),
        "unet_hybrid_sup_phys": TrainConfig(
            run_name="unet_hybrid_sup_phys",
            arch="unet",
            mode="hybrid_sup_phys",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            sup_dataset_path=sup_path,
            sup_weight=0.15,
            base_ch=32,
            hinge_weight=0.002,
            hinge_margin=0.045,
        ),
        "fno_unet_phys": TrainConfig(
            run_name="fno_unet_phys",
            arch="fno_unet",
            mode="nominal_phys",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=800,
            base_ch=32,
            hinge_weight=0.002,
            hinge_margin=0.045,
        ),
        "unrolled6_phys": TrainConfig(
            run_name="unrolled6_phys",
            arch="unrolled6",
            mode="nominal_phys",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=800,
            unrolled_width=32,
            unrolled_hidden=20,
            hinge_weight=0.002,
            hinge_margin=0.045,
        ),
        # Group B: Process-Robust Neural ILT (Symmetric Process Window, non-bowtie)
        "unet_robust_bal": TrainConfig(
            run_name="unet_robust_bal",
            arch="unet",
            mode="robust_bal",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=800,
            base_ch=32,
            pw_gain_delta=0.15,
            pw_core_delta=0.22,
            pw_drift_radius=1,
            pw_nominal_weight=0.45,
            hinge_weight=0.002,
        ),
        "unrolled6_robust_bal": TrainConfig(
            run_name="unrolled6_robust_bal",
            arch="unrolled6",
            mode="robust_bal",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=800,
            unrolled_width=32,
            unrolled_hidden=20,
            pw_gain_delta=0.15,
            pw_core_delta=0.22,
            pw_drift_radius=1,
            pw_nominal_weight=0.45,
            hinge_weight=0.002,
        ),
        "unrolled6_robust_strong": TrainConfig(
            run_name="unrolled6_robust_strong",
            arch="unrolled6",
            mode="robust_strong",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=800,
            unrolled_width=32,
            unrolled_hidden=20,
            pw_gain_delta=0.18,
            pw_core_delta=0.25,
            pw_drift_radius=1,
            pw_nominal_weight=0.20,
            pw_worst_case_tau=4.0,
            hinge_weight=0.001,
        ),
        # Group C: Geometric Diversity + Universal Process Conditioning (strictly NO bowties)
        "unrolled6_universal": TrainConfig(
            run_name="unrolled6_universal",
            arch="unrolled6",
            mode="universal_nom",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=450,  # 8 families x 450 = 3600 diverse non-bowtie layouts
            diverse_shapes=True,
            unrolled_width=36,
            unrolled_hidden=24,
            hinge_weight=0.002,
            hinge_margin=0.04,
        ),
        "unrolled6_universal_rob": TrainConfig(
            run_name="unrolled6_universal_rob",
            arch="unrolled6",
            mode="universal_rob",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=450,  # 8 families x 450 = 3600 diverse non-bowtie layouts
            diverse_shapes=True,
            unrolled_width=36,
            unrolled_hidden=24,
            pw_gain_delta=0.15,
            pw_core_delta=0.22,
            pw_drift_radius=1,
            pw_nominal_weight=0.42,
            hinge_weight=0.0015,
        ),
        # Extra high-impact ablations on GPU 0
        "unet_robust_strong": TrainConfig(
            run_name="unet_robust_strong",
            arch="unet",
            mode="robust_strong",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=800,
            base_ch=32,
            pw_gain_delta=0.18,
            pw_core_delta=0.25,
            pw_drift_radius=1,
            pw_nominal_weight=0.20,
            pw_worst_case_tau=4.0,
            hinge_weight=0.0,
        ),
        "unet_universal": TrainConfig(
            run_name="unet_universal",
            arch="unet",
            mode="universal_nom",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=450,
            diverse_shapes=True,
            base_ch=32,
            hinge_weight=0.002,
            hinge_margin=0.04,
        ),
        "u_unrolled8_phys": TrainConfig(
            run_name="u_unrolled8_phys",
            arch="unrolled8",
            mode="nominal_phys",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=1000,
            unrolled_width=32,
            unrolled_hidden=20,
            use_unet_init=True,
            hinge_weight=0.002,
            hinge_margin=0.045,
        ),
        "unet_robust_max": TrainConfig(
            run_name="unet_robust_max",
            arch="unet",
            mode="robust_strong",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=800,
            base_ch=32,
            pw_gain_delta=0.20,
            pw_core_delta=0.28,
            pw_drift_radius=2,
            pw_nominal_weight=0.12,
            pw_worst_case_tau=5.0,
            hinge_weight=0.0,
        ),
        "unet_lowdose": TrainConfig(
            run_name="unet_lowdose",
            arch="unet",
            mode="nominal_phys",
            epochs=90,
            batch_size=32,
            lr=1.5e-3,
            n_train_per_fam=800,
            base_ch=32,
            hinge_weight=0.002,
            hinge_margin=0.035,
            dose_weight=0.10,
        ),
        "unrolled6_robust_max": TrainConfig(
            run_name="unrolled6_robust_max",
            arch="unrolled6",
            mode="robust_strong",
            epochs=90,
            batch_size=32,
            lr=1.2e-3,
            n_train_per_fam=800,
            unrolled_width=32,
            unrolled_hidden=20,
            pw_gain_delta=0.20,
            pw_core_delta=0.28,
            pw_drift_radius=2,
            pw_nominal_weight=0.12,
            pw_worst_case_tau=5.0,
            hinge_weight=0.0,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Run names, all (16 models), or legacy subsets queue0 / queue1")
    args = parser.parse_args()
    cfgs = get_configs()

    expanded = []
    for r in args.runs:
        if r == "all":
            expanded.extend(cfgs)
        elif r == "queue0":
            expanded.extend(["unet_sup", "unet_phys", "unet_hybrid_sup_phys", "fno_unet_phys", "unet_robust_bal"])
        elif r == "queue1":
            expanded.extend([
                "unrolled6_phys",
                "unrolled6_robust_bal",
                "unrolled6_robust_strong",
                "unrolled6_universal",
                "unrolled6_universal_rob",
            ])
        else:
            expanded.append(r)

    for name in expanded:
        if name not in cfgs:
            raise ValueError(f"Unknown run '{name}'. Available: {list(cfgs)}")
        train_model(cfgs[name])


if __name__ == "__main__":
    main()
