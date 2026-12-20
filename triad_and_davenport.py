import numpy as np

def yrp2dcm(angles):
    """
    Computes the Direction Cosine Matrix (DCM) for yaw, roll, and pitch.
    
    Parameters:
    angles (np.ndarray): A 1D numpy array of shape (3,) containing [yaw, roll, pitch] in radians.
    
    Returns:
    np.ndarray: A 3x3 Direction Cosine Matrix (DCM).
    """
    yaw, roll, pitch = angles[0], angles[1], angles[2]
    
    # Precompute cosines and sines
    cy, sy = np.cos(yaw), np.sin(yaw)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    
    # 1. Yaw rotation (about Z-axis)
    R_yaw = np.array([
        [cy, -sy, 0],
        [sy,  cy, 0],
        [0,    0, 1]
    ])
    
    # 2. Roll rotation (about X-axis)
    R_roll = np.array([
        [1,  0,   0],
        [0, cr, -sr],
        [0, sr,  cr]
    ])
    
    # 3. Pitch rotation (about Y-axis)
    R_pitch = np.array([
        [cp, 0, sp],
        [0,  1,  0],
        [-sp, 0, cp]
    ])
    
    # Combined DCM (applied sequentially: Yaw -> Roll -> Pitch)
    dcm = R_pitch @ R_roll @ R_yaw
    
    return dcm

def col(data):
    # Reshapes a 1D array into a column vector (N rows, 1 column)
    return np.array(data).reshape(-1, 1)

def compute_dcm_angular_error(R_err):
  """Computes the total angular error (in degrees) from a relative DCM R_err.

  Parameters:
  R_err (numpy.ndarray): 3x3 relative rotation matrix (R1.T @ R2)

  Returns:
  float: Angular error in degrees
  """
  # Compute the trace of the relative rotation matrix
  trace_val = np.trace(R_err)

  # Calculate the argument for arccos
  arg = (trace_val - 1.0) / 2.0

  # Clamp the value to [-1, 1] to prevent NaN from floating-point errors
  arg = np.clip(arg, -1.0, 1.0)

  # Compute and return the angle in degrees
  return np.arccos(arg)*180/np.pi

def quaternion_to_dcm(q):
  """Converts a quaternion [qx, qy, qz, qw] into a 3x3 Direction Cosine Matrix (DCM).

  Parameters:
  q (numpy.ndarray or list): 4-element quaternion vector [qx, qy, qz, qw]

  Returns:
  numpy.ndarray: 3x3 rotation matrix
  """
  # Normalize the quaternion to ensure it's a unit quaternion
  q = q / np.linalg.norm(q)
  qx, qy, qz, qw = q

  # Compute DCM elements
  R = np.array([
      [
          1.0 - 2.0 * (qy**2 + qz**2),
          2.0 * (qx * qy - qz * qw),
          2.0 * (qx * qz + qy * qw),
      ],
      [
          2.0 * (qx * qy + qz * qw),
          1.0 - 2.0 * (qx**2 + qz**2),
          2.0 * (qy * qz - qx * qw),
      ],
      [
          2.0 * (qx * qz - qy * qw),
          2.0 * (qy * qz + qx * qw),
          1.0 - 2.0 * (qx**2 + qy**2),
      ],
  ])

  return R

def davenport_q_method(body_vectors, ref_vectors, weights=None):
  """Computes the optimal attitude quaternion using Davenport's q-method.

  Parameters:
  body_vectors (list or ndarray): Array of 3D sensor measurements in body frame
  (Nx3).
  ref_vectors (list or ndarray): Array of corresponding 3D reference vectors
  (Nx3).
  weights (list or ndarray, optional): Confidence weights for each measurement
  (N,).

  Returns:
  numpy.ndarray: The optimal 4-element attitude quaternion [q_x, q_y, q_z, q_w].
  """
  body_vectors = np.array(body_vectors)
  ref_vectors = np.array(ref_vectors)
  N = len(body_vectors)

  if weights is None:
    weights = np.ones(N)

  # 1. Form the 3x3 Attitude Profile Matrix (B)
  B = np.zeros((3, 3))
  for i in range(N):
    b = body_vectors[i].reshape(3, 1)
    r = ref_vectors[i].reshape(3, 1)
    B += weights[i] * (b @ r.T)

  # 2. Extract intermediate components
  sigma = np.trace(B)
  S = B + B.T
  z = np.array([B[1, 2] - B[2, 1], B[2, 0] - B[0, 2], B[0, 1] - B[1, 0]])

  # 3. Assemble Davenport's 4x4 K-matrix
  K = np.zeros((4, 4))
  K[0:3, 0:3] = S - sigma * np.eye(3)
  K[0:3, 3] = z
  K[3, 0:3] = z
  K[3, 3] = sigma

  # 4. Solve the eigenvalue problem
  eigenvalues, eigenvectors = np.linalg.eigh(K)

  # The optimal quaternion corresponds to the largest eigenvalue
  max_index = np.argmax(eigenvalues)
  q_opt = eigenvectors[:, max_index]

  return q_opt

ypr = np.array([30,20,-10])*np.pi/180
BN_true = np.transpose(yrp2dcm(ypr)) # the function returns NB (tested for yaw = 90º)

e1 = np.array([1,0,0])
e2 = np.array([0,1,0])
e3 = np.array([0,0,1])

SN = col(e2)
MN = col(e3)

SB = col(BN_true @ e2)
MB = col(BN_true @ e3)

T1B = SB
T2B = np.cross(SB,MB,axis=0)/np.linalg.norm(np.cross(SB,MB,axis=0))
T3B = np.cross(T1B,T2B,axis=0)

BT = np.hstack([T1B,T2B,T3B])

T1N = SN
T2N = np.cross(SN,MN,axis=0)/np.linalg.norm(np.cross(SN,MN,axis=0))
T3N = np.cross(T1N,T2N,axis=0)

NT = np.hstack([T1N,T2N,T3N])
TN = np.transpose(NT)

BN = np.dot(BT,TN)

errorDCM = BN @ np.transpose(BN_true)
print("ERROR USING TRIAD")
print(compute_dcm_angular_error(errorDCM))

# now using Davenport's Q method
q_BN = davenport_q_method([SB,MB],[SN,MN])
NB_Q = quaternion_to_dcm(q_BN)
BN_Q = np.transpose(NB_Q)
errorDCM_Q = BN_Q @ np.transpose(BN_true)

print("ERROR USING Q METHOD")
print(compute_dcm_angular_error(errorDCM_Q))
