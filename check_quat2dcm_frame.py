import numpy as np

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

theta = np.pi/2
q = np.array([0,0,np.sin(theta/2), np.cos(theta/2)])

C = quaternion_to_dcm(q)
print(C)