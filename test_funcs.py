import numpy as np

def quaternion_multiply(q1, q2):
    """Multiplies two quaternions in [x, y, z, w] format."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

def f(q, w, dt):
    """Propagation: q_k = f(q_{k-1}, w) using exponential map"""
    w_norm = np.linalg.norm(w)
    if(w_norm < 1e-6):
        return q
    
    u = w/w_norm
    theta = w_norm * dt
    qvector = u * np.sin(theta/2)
    qscalar = np.cos(theta/2)
    dq = np.append(qvector,qscalar)
    newq = quaternion_multiply(dq,q) 
    return newq / np.linalg.norm(newq)

qk0 = np.array([0,0,0,1])
w = np.array([0,10,0])
dt = 0.01
t=0
end = 9 # 9s
theta = 0
while(t < end+0.01):
    qk1 = f(qk0,w,dt)
    qk0 = qk1
    theta += 10*dt
    t+=dt

print(theta)

print(qk1)

print("FINAL TRUE QUAT")
print(np.array([0,np.sin(theta/2),0,np.cos(theta/2)]))