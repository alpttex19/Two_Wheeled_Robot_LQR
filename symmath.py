import sympy as sp
import numpy as np

M, m, J_w, r, L, J_p, D, g, J_d = sp.symbols('M, m, J_w, r, L, J_p, D, g, J_d')

A_1 = sp.Matrix([
    [1, 0, 0, 0, 0, 0],
    [0, M+2*m+2*J_w/r**2, 0, M*L, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, -2*L*(m+J_w/r**2), 0, J_p, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, D*m+(2*J_d)/D+(D*J_w)/(r**2)]
])

A_2 = sp.Matrix([
    [0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, M*g*L, 0, 0, 0],
    [0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0]
    ])

B_1 = sp.Matrix([
    [0, 0], 
    [1/r, 1/r],
    [0, 0],
    [-(1+1/r), -(1+1/r)],
    [0, 0],
    [1/r, 1/r]
])

A = A_1.inv() * A_2
B = A_1.inv() * B_1
sp.pprint(A)
sp.pprint(B)
# values = {a_1: 2, a_2: 1, b_1: 1, b_2: 1, b_3: 1, b_4: 1, b_5: 1, b_6: 1}

# A_num = np.array(A.subs(values)).astype(np.float64)
# B_num = np.array(B.subs(values)).astype(np.float64)

# 计算 Q_k
# Q_k = [B_num]
# for i in range(1, 6):
#     Q_k.append(np.linalg.matrix_power(A_num, i).dot(B_num))
# Q_k = np.hstack(Q_k)
# print(Q_k)
# rank_Q = np.linalg.matrix_rank(Q_k)
# print(rank_Q)