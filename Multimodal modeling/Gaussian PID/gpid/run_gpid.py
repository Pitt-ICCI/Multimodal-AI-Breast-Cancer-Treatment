"""Run GPID with and without bias correction and print the atoms.

Usage:
  python run_gpid.py --mri mri_features.npy --mammo mammo_features.npy --labels labels.npy --k 30

Inputs are NumPy arrays with one row per patient, in the same patient order:
  --mri     (N, d_mri)    MRI features
  --mammo   (N, d_mammo)  mammography features
  --labels  (N,)          binary outcome (0/1)
"""
import argparse

import numpy as np

from gpid import gpid, mi_bias

ATOMS = ["redundancy", "unique_mri", "unique_mammo", "synergy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mri", required=True)
    parser.add_argument("--mammo", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--k", type=int, default=30, help="principal components per modality")
    args = parser.parse_args()

    x_mri = np.load(args.mri)
    x_mammo = np.load(args.mammo)
    y = np.load(args.labels).ravel()
    n, k = len(y), args.k
    print(f"N = {n}, positives = {int(y.sum())}, k = {k}")
    print(f"Bias: {mi_bias(k, 1, n):.3f} bits per marginal MI term, "
          f"{mi_bias(2 * k, 1, n):.3f} bits for the joint MI term\n")

    print(f"{'':22s}{'Redundancy':>12s}{'Unique MRI':>12s}{'Unique mammo':>14s}"
          f"{'Synergy':>10s}{'Joint MI (bits)':>17s}")
    for label, correct in [("Without correction", False), ("With correction", True)]:
        res = gpid(x_mri, x_mammo, y, k=k, bias_correction=correct)
        pct = [100 * res[a] / res["I_joint"] if res["I_joint"] > 0 else float("nan")
               for a in ATOMS]
        print(f"{label:22s}{pct[0]:11.2f}%{pct[1]:11.2f}%{pct[2]:13.2f}%{pct[3]:9.2f}%"
              f"{res['I_joint']:17.3f}")


if __name__ == "__main__":
    main()
