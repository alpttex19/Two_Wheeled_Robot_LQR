# d mean x axis dis, a mean z axis dis
const a1 = 0.123
const a2 = 0.02872
const a3 = 0.04375

const d1 = 0.28358
const d2 = 0.247882
const d3 = 0.091
const d4 = 0.135028

# Define unit vectors
const ex = 1. * I[1:3,1]
const ey = 1. * I[1:3,2]
const ez = 1. * I[1:3,3]
const zv = zeros(3)

# horizonal status
const P = hcat(a1* ez, zv, zv, -d1*ex+a2*ez, d2*ex+a3*ez, zv, zv, d3*ex)
const P0 = P[:,1] 
const P1 = P[:,2] 
const P2 = P[:,3] 
const P3 = P[:,4] 
const P4 = P[:,5] 
const P5 = P[:,6] 
const P6 = P[:,7] 
const P7 = P[:,8] 

# anything starts with a Q indicates it is a quaternion
const QP0 = quat(0., P0...) 
const QP1 = quat(0., P1...) 
const QP2 = quat(0., P2...) 
const QP3 = quat(0., P3...) 
const QP4 = quat(0., P4...) 
const QP5 = quat(0., P5...) 
const QP6 = quat(0., P6...) 
const QP7 = quat(0., P7...) 

const H = hcat(ez, ez, -ey, ey, ex, ey, ex)
const H0 = H[:,1] 
const H1 = H[:,2] 
const H2 = H[:,3] 
const H3 = H[:,4] 
const H4 = H[:,5] 
const H5 = H[:,6] 
const H6 = H[:,7] 
const QH5 = quat(0., H5...) 
const QH6 = quat(0., H6...) 

# The index are reversed due to the reversed index in IK
const J1MAX = 3.14
const J2MAX = 2.618
const J3MAX = 0.0
const J4MAX = 0.0
const J5MAX = 1.832
const J6MAX = 1.22
const J7MAX = 3.14

const J1MIN = -3.14
const J2MIN = -2.618
const J3MIN = -3.14
const J4MIN = -2.967
const J5MIN = -1.832
const J6MIN = -1.22
const J7MIN = -3.14