using LinearAlgebra
using Quaternions

# 辅助函数：生成叉乘矩阵
function hat(k::Vector{Float64})
    @assert length(k) == 3
    return [0    -k[3]  k[2];
            k[3]  0    -k[1];
            -k[2] k[1]  0]
end

# 预计算叉乘矩阵的三维数组 (3x3x7)
const K = cat([ hat(H[:,i]) for i in 1:size(H,2) ]...; dims=3)

# 旋转矩阵函数 (支持标量 theta)
function rot(khat::Matrix{Float64}, theta::Real) 
    khat_sq = khat * khat
    # 应用 Euler-Rodrigues 公式
    R = I + sin(theta) * khat + (1 - cos(theta)) * khat_sq
    return R::Matrix{Float64}
end

# 正向运动学函数
function fwdkin_inter(P::Matrix{Float64}, H::Matrix{Float64}, K::Array{Float64, 3}, theta::Vector{Float64}, end_idx::Int=7) 
    # 初始化位置和旋转
    p = P[:, 1]  # 初始位置 (列向量)
    R = Matrix{Float64}(I, 3, 3)
    
    # 遍历所有关节
    for i in 1:end_idx
        R = R * rot(K[:,:,i], theta[i])
        # 更新位置
        p += R * P[:, i+1]
    end
    
    return R, p::Vector{Float64}
end




# 批量正向运动学 (theta 为 7×N 矩阵)
function fwdkin_inter_batch(P::Matrix{T}, H::Matrix{T}, K::Array{Float64, 3}, theta::Matrix{T}) where T <: Real
    n_samples = size(theta, 2)
    R_batch = [Matrix{T}(I, 3, 3) for _ in 1:n_samples]  # 存储每个样本的旋转矩阵
    p_batch = repeat(P[:, 1], 1, n_samples)              # 3×N 位置矩阵
    p_fk_03 = similar(p_batch)

    # 逐关节处理
    for i in 1:7
        # 为所有样本生成当前关节的旋转矩阵
        R_i_all = rot_batch(K[:, :, i], theta[i, :])  # 3×3×N

        # 更新每个样本的旋转和位置
        for j in 1:n_samples
            R = R_batch[j] * R_i_all[:,:, j]  # 矩阵乘法
            R_batch[j] = R
            p_batch[:, j] += R * P[:, i+1]
        end
        if i==3
            p_fk_03 =copy(p_batch)
        end
    end

    # 将结果转换为 3×3×N 和 3×N
    R_result = cat(R_batch..., dims=3)
    return p_fk_03, p_batch
end

# 批量旋转矩阵生成函数
function rot_batch(khat::Matrix{T}, theta::AbstractVector{T}) where T <: Real
    khat_sq = khat * khat
    theta_3d = reshape(theta, 1, 1, :)  # 1×1×N

    # 广播计算所有旋转矩阵 (3×3×N)
    I_batch = repeat(Matrix{T}(I, 3, 3), 1, 1, size(theta_3d, 3))
    R = I_batch .+ sin.(theta_3d) .* khat .+ (1 .- cos.(theta_3d)) .* khat_sq
    return R
end