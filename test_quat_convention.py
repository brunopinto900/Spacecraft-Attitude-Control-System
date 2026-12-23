"""
Isolated, hand-verifiable test of the quaternion/DCM/MRP convention mismatch found
while integrating mekf_vs_ekf.py's MEKF into main.py.

Setup: N frame = standard basis (n1,n2,n3). Body frame B = N rotated +90deg about n3.
This is simple enough to derive BN, the quaternion, and the MRP all by hand, so every
conversion function's actual output can be checked against a known-correct answer
instead of comparing two black-box functions against each other.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from main import MRP2DCM, DCM2MRP, dcm2quat
from mekf_vs_ekf import A_of_q

np.set_printoptions(precision=4, suppress=True)

n1 = np.array([1., 0., 0.])
n2 = np.array([0., 1., 0.])
n3 = np.array([0., 0., 1.])
theta = np.pi / 2  # +90 deg about n3

# -----------------------------------------------------------------------------
# Hand-derived ground truth
# -----------------------------------------------------------------------------
# Body axes rotated +90deg about n3 (right-hand rule), expressed in N components:
#   b1 = n1 rotated -> n2
#   b2 = n2 rotated -> -n1
#   b3 = n3 rotated -> n3
b1, b2, b3 = n2, -n1, n3
BN_hand = np.array([b1, b2, b3])  # rows = body axes in N components; v_B = BN @ v_N

print("=" * 70)
print("Body frame = N rotated +90deg about n3")
print("=" * 70)
print("\nHand-derived BN (v_B = BN @ v_N):\n", BN_hand)
print("Orthogonality check BN @ BN.T (should be I):\n", BN_hand @ BN_hand.T)
print("det(BN) (should be +1):", np.linalg.det(BN_hand))

# Known textbook quaternion for a +90deg rotation about n3, scalar-last [qx,qy,qz,qw]:
q_known = np.array([0., 0., np.sin(theta / 2), np.cos(theta / 2)])
print("\nKnown textbook quaternion (scalar-last, [qx,qy,qz,qw]):", q_known)

# Known MRP for this rotation: sigma = tan(theta/4) * axis
sigma_known = np.array([0., 0., np.tan(theta / 4)])
print("Known MRP (tan(theta/4)*axis):                          ", sigma_known)

# -----------------------------------------------------------------------------
# mekf_vs_ekf.py's A_of_q on the KNOWN quaternion
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("mekf_vs_ekf.py: A_of_q(q_known)")
print("=" * 70)
C_from_Aofq = A_of_q(q_known)
print("A_of_q(q_known) =\n", C_from_Aofq)
print("Matches hand-derived BN?  ", np.allclose(C_from_Aofq, BN_hand))
print("Matches BN.T (= NB)?      ", np.allclose(C_from_Aofq, BN_hand.T))

# -----------------------------------------------------------------------------
# main.py's own round trip: BN_hand -> dcm2quat -> MRP2DCM(DCM2MRP(.)) -> dcm2quat
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("main.py: dcm2quat(BN_hand) and DCM2MRP(BN_hand)")
print("=" * 70)
q_sf = dcm2quat(BN_hand)  # scalar-first [q0,q1,q2,q3]
print("dcm2quat(BN_hand) [scalar-first, q0,q1,q2,q3] =", q_sf)
q_reordered = np.array([q_sf[1], q_sf[2], q_sf[3], q_sf[0]])  # same numbers, scalar-last order
print("Same components, reordered to scalar-last      =", q_reordered)
print("Matches known quaternion q_known?               ", np.allclose(q_reordered, q_known))
print("Matches -q_known (same rotation, other sign)?   ", np.allclose(q_reordered, -q_known))

sigma_from_main = DCM2MRP(BN_hand)
print("\nDCM2MRP(BN_hand)        =", sigma_from_main)
print("Matches known MRP?       ", np.allclose(sigma_from_main, sigma_known))

# -----------------------------------------------------------------------------
# The actual bridge used in main.py's integration: does A_of_q(reordered quaternion)
# reproduce BN_hand, or its transpose?
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("The bridge: A_of_q(reorder(dcm2quat(BN_hand)))")
print("=" * 70)
C_bridge = A_of_q(q_reordered)
print("A_of_q(q_reordered) =\n", C_bridge)
print("Matches BN_hand?   ", np.allclose(C_bridge, BN_hand))
print("Matches BN_hand.T? ", np.allclose(C_bridge, BN_hand.T))
