using LinearAlgebra
using Quaternions

# All parameters related to TaiKe C05 7DoF 
include("DH_piper.jl")
include("FK_piper.jl")

R_07 = [ 0.64140618  0.5621572   0.52208945;
         0.31830934  0.42418195 -0.84779056;
        -0.69805249  0.70996405  0.09313303]
p_07 = [ 0.58221792,  0.0178262 , -0.14137951]
q_old = [0., .1, .2, .3, .4, .5, .6]
arm_side = true

# R_07 = [1.0 0.0 0.0;
# 		0.0 1.0 0.0;
# 		0.0 0.0 1.0]
# p_07 = [0.6, 0.0, 0.0]
# q_old = [0., 0., 0., 0., 0., 0., 0.]

"""
    quat_from_axisangle(axis, theta)

Compute the quaternion representing the rotation with `theta` radian about a unit `axis` 

must make sure `axis` is a unit vector of length 3!! no checks to help with speed

"""
function quat_from_axisangle(axis::AbstractVector, theta::Real)
    s, c = sincos(theta / 2)
    return Quaternion(c, s*axis...)
end

"""
    vec_from_quat(Q::Quaternion)

Compute the vector part [x,y,z] of a quaterion `Q` (quat(s,x,y,z))

"""
function vec_from_quat(Q::Quaternion)
	return [Q.v1, Q.v2, Q.v3]
end

"""
	quat_from_rotmatrix(dcm::AbstractMatrix{T}) where {T<:Real}

Convert a rotation matrix `dcm` into quaternion

"""
function quat_from_rotmatrix(dcm::AbstractMatrix{T}) where {T<:Real}
	if (dcm[3,3] < 0) 
		if (dcm[1,1] > dcm[2,2]) 
			#4x^2
			t = 1 + dcm[1,1] - dcm[2,2] - dcm[3,3]
			# 4xs , 4x^2, 4xy, 4xz
			q = quat(dcm[3,2]-dcm[2,3], t, dcm[1,2]+dcm[2,1], dcm[3,1]+dcm[1,3])
		else 
			#4y^2
			t = 1 -dcm[1,1] +  dcm[2,2] - dcm[3,3]
			#4ys, 4xy, 4y^2, 4yz
			q = quat( dcm[1,3]-dcm[3,1], dcm[1,2]+dcm[2,1], t, dcm[2,3]+dcm[3,2])
		end
	else 
		if (dcm[1,1] < -dcm[2,2]) 
			#4z^2
			t = 1 -dcm[1,1] - dcm[2,2] + dcm[3,3]
			#4zs, 4xz, 4yz, 4z^2
			q = quat( dcm[2,1]-dcm[1,2], dcm[3,1]+dcm[1,3], dcm[2,3]+dcm[3,2], t)
		else 
			#4s^2
			t = 1 + dcm[1,1] + dcm[2,2] + dcm[3,3]
			#4s^2, 4xs, 4ys, 4zs
			q = quat( t, dcm[3,2]-dcm[2,3], dcm[1,3]-dcm[3,1], dcm[2,1]-dcm[1,2])
		end
	end
	q *= 0.5 / sqrt(t);
	return q
end

"""
	dist_quat(Q1::Quaternion, Q2::Quaternion)

Return the distance between rotation `Q1` and `Q2` based on distance function 2 in the following paper

Metrics for 3D Rotations: Comparison and Analysis, DOI 10.1007/s10851-009-0161-2

"""
function dist_quat(Q1::Quaternion, Q2::Quaternion)
				return min(norm(Q1-Q2), norm(Q1+Q2))
end


function sp4(h, p, k, d)
	A = [h' * cross(k,p), -h'*cross(k,cross(k,p))]
	b = d - dot(h,k)*dot(k,p)
	x_ls = b * A
	xN = [A[2],-A[1]]
	if norm(A)^2 > b^2
		xi = sqrt(norm(A)^2 - b^2)
		is_LS = false
	else
		xi = 0.
		is_LS = true
	end
	sc_1 = x_ls + xi * xN
	sc_2 = x_ls - xi * xN
	theta = [atan(sc_1...), atan(sc_2...)]
	return theta, is_LS
end


function sp2(p1, p2, k1, k2)
	p1 = normalize(p1)
	p2 = normalize(p2)
	theta1, t1_is_LS = sp4(k2, p1, k1, k2'*p2)
	theta2, t2_is_LS = sp4(k1, p2, k2, k1'*p1)
	theta1 = [theta1[1], theta1[end]]
	theta2 = [theta2[end], theta2[1]]
	# not checking if p1 and p2 has the same length 
	# the problem is evoked for 2 times: 
	# 1. when solving spherical wrist problem on q5, q6, norm(p1) = norm(p2) = norm(H6)
	# 2. when solving q2 and q3, if the lengths are not the same, 
	#    then the previous problem of solving q4 is also least square. 
	#    As a result, the position is inaccurate.
	return theta1, theta2, t1_is_LS || t2_is_LS
end

# about 600ms on Ryzen 5800X from 100 solutions
function IK_w_quaternion(Q07, p_07, q_old)
	"""
	Q07 : Quaternion representing the rotation between world and j7 frame
	p_07 : 3x1 vector representing the position of j7 frame in world frame
	q_old : 7x1 vector representing the old joint angles
	arm_side : boolean,false=left, true=right
	"""
	start_time = time_ns()
	NumofSoln = 1
	# a matrix of all solutions
	# each column corresponds to a solution of length 10, consists of
	# 1-7: q1 - q7
	# 8: 1. means q234 is LS (position is inaccurate), 0. means not LS (position accurate)
	# 9: 1. means q567 is LS (rotation is inaccurate), 0. means not LS (rotation accurate)
	# 10: stereo sew
	solution = zeros(9, NumofSoln) 
	q_old = Vector{Float64}(q_old)
	# top speed of J7 on Taike is 210deg/s, 2.1 deg per 10ms 
	# q1_max = min(q_old[1] + deg2rad(4.2), J1MAX)
	# q1_min = max(q_old[1] - deg2rad(4.2), J1MIN)
	# #q1 = range(q1_min, q1_max, 10) |> collect # TODO: potentially expose this as a param 
	# solution[1,1:31] = range(q1_min, q1_max, 31)|> collect
	# solution[1,32:62] = range(-pi/2, pi/2, 31)|> collect
	q1 = solution[1,:]

	# Quaternion representing rotation between world and j1 frame
	Q01 = quat_from_axisangle.(Ref(H0), q1)

	# Compute wrist point
	W = p_07 - vec_from_quat(Q07 * QP7 * conj(Q07))
	p_1W = W - P0
	# p_1s = rot(H0, q1) * P1
	Qp_1S = Q01 .* QP1 .* conj(Q01)
	# Shoulder (J2) to Wrist (J567) Vector
	Qp_SW = quat(0., p_1W...) .- Qp_1S
	p_SW = vec_from_quat.(Qp_SW)

	# start solving problem 3
	# \|p34 + R34 p45\| = \|R10 p07 - p12\|
	# where R34 = rot(H3, q4) are unknown
	A = [2* P3' * cross(H3, P4) , -2* P3' * cross(H3, cross(H3,P4))]
	norm_offset = norm(P3+H3'*P4*H3)^2+norm(cross(H3, P4))^2
	A_perp = [A[2], -A[1]]
	A_perp = normalize(A_perp)

	b = norm.(Qp_SW).^2 .- norm_offset
	x_ls = (A*b') / norm(A)^2

	# The shoulder to wrist distance is maxed when q4 = 0.17708
	# This is due to the fact that the axis of J3/J5 do not pass J4 
	# As a result, for LS solution, q4 = 0.17708 (or pi + 0.17708 if b is negative)
	# If none LS, only select q4 with rad greater than 0.17708 
	

	xi =  1. .- (b./norm(A)).^2
	xi = @. sqrt(max(xi, 0.))
	tmp = x_ls + A_perp * xi'
	q4 = atan.(tmp[1,:], tmp[2,:])
	# the maximum of J4 is limited to 170 degree
	# Notice that the wrist to shoulder distance is minimum when q4 = pi + 0.17708 (or actually 0.17708-pi)
	# Since Julia's atan returns value from -pi to pi
	# we need to wrap everything to 0 to 2pi
	solution[4,:] = min.(q4, J4MAX)

	# start solving problem 2 
	# R21(R10 p07 - p12) = R21 * (R10 p_SW) = R23(p34 + R34 p45)
	# where R21 = rot(-H1, q2) and R23 = rot(H2, q3) are unknown

	Q34 = quat_from_axisangle.(Ref(H3), solution[4,:])
	Qtmp1 = @. conj(Q01) * Qp_SW * Q01
	tmp1 = @. vec_from_quat(Qtmp1)
	Qtmp2 =  @. QP3 + Q34 * QP4 * conj(Q34)
	tmp2 = @. vec_from_quat(Qtmp2)

	# Compute the previous rotation Q03_old
	# This will be used to select 1 out of 2 solutions that is the closest

	Q03 = similar(Q34)

	#TODO:Maybe Vectorize this, could save 100 us
	for i in 1:NumofSoln
		# q2, q3, is_LS = sp2(rot(H0, -q1[i]) * p_SW[i], P3 + rot(H3, solution[4, i]) * P4, -H1, H2)
		q2, q3, is_LS = sp2(tmp1[i], tmp2[i], -H1, H2)
		@. q2 = max(q2, J2MIN)
		@. q2 = min(q2, J2MAX)
		@. q3 = max(q3, J3MIN)
		@. q3 = min(q3, J3MAX)
		#Selection of solution
		#Make Q03 to be close to the original Q03_old
		error_from_old = @. hypot(q2 - q_old[2], q3 - q_old[3])
		minindex = argmin(error_from_old)
		solution[2,i] = q2[minindex]
		solution[3,i] = q3[minindex]
	end

	Q12 = quat_from_axisangle.(Ref(H1), solution[2,:])
	Q23 = quat_from_axisangle.(Ref(H2), solution[3,:])

	# Wrist Location Error
	solution[8,:] = @. norm(conj(Q12)*Qtmp1*Q12 - Q23*Qtmp2*conj(Q23))

	Q03 = Q01 .* Q12 .* Q23
	# start solving problem 2 
	# Notice that: R54 R40 R07 = R56 R67
	# Hence: R54 (R40 R07 H6) = R56 (R67 H6) = R56 H6
	# where R54= rot(-H4, q5) and R56 = rot(H5, q6) are unknown
	
	Q04 = Q03 .* Q34 
	Qtmp3 = @. (conj(Q04)*Q07*QH6*conj(Q07)*Q04) # R47 H6
	tmp3 = @. vec_from_quat(Qtmp3)

	# Compute the previous rotation Q03_old
	# This will be used to select 1 out of 2 solutions that is the closest
	
	Q46 = similar(Q34)

	# TODO: Maybe Vectorize this, could save 100 us
	for i in 1:NumofSoln
		q5, q6, is_LS = sp2(tmp3[i], H6, -H4, H5);
		@. q5 = max(q5, J5MIN)
		@. q5 = min(q5, J5MAX)
		@. q6 = max(q6, J6MIN)
		@. q6 = min(q6, J6MAX)

		error_from_old = @. hypot(q5 - q_old[5], q6 - q_old[6])
		minindex = argmin(error_from_old)
		solution[5,i] = q5[minindex]
		solution[6,i] = q6[minindex]
	end

	Q46 = quat_from_axisangle.(Ref(H4), solution[5,:]) .* quat_from_axisangle.(Ref(H5), solution[6,:])

	# start solving problem 1 with inline vectorized code
	# R67 * H5 = (R60 * R07 * H5) 
	# wherr R67 = rot(H6, q7) is unknown
	Q67 = @. conj(Q46)*conj(Q04)*Q07
	tmp4 = @. vec_from_quat( Q67 * QH5 * conj(Q67)) #R67 H5
  	solution[7,:]= atan.(dot.(Ref(cross(H6,H5)), tmp4), dot.(Ref(-cross(H6, cross(H6, H5))), tmp4))
	@. solution[7,:] = max(solution[7,:], J7MIN)
	@. solution[7,:] = min(solution[7,:], J7MAX)
	 
	# end point rotation error 
	solution[9,:] = dist_quat.(Q04 .* Q46 .* quat_from_axisangle.(Ref(H6), solution[7,:]), Q07)


	# TODO: needs to consider joint limits. currently only J4 is considered
	return solution

end

IK_w_rotation_matrix(R_07, p_07, q_old) = IK_w_quaternion(quat_from_rotmatrix(R_07), p_07, q_old)

IK(q_07, p_07, q_old) = IK_w_quaternion(quat(q_07...), p_07, q_old)

function IK_taike_w_quaternion(q_07, p_07, q_old)
	q_07 = conj(q_07)
	p_07 = - q_07 * quat(0., p_07...) * conj(q_07)

end

IK_taike(q_07, p07, q_old) = IK_taike_w_quaternion(quat(q_07...), p_07, q_old)

# main function for testing
function main()
	R_07 = [0.6599557456319313 -0.07081322339763302 0.7479598259261248; 0.6224468324596157 0.6090482745684511 -0.4915487158015813; -0.42073549240394825 0.7899656237060126 0.44602237476877515]
	p_07 = [0.07127695285181299, 0.06277271106593393, 0.28962273560611207]
	q_old = [0.,0.,0.,0.,0.,0.,0.]
	q_new = IK_w_rotation_matrix(R_07, p_07, q_old)
end

@time main()