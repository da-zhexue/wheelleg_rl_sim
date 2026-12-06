% 双轮腿机器人 LQR 矩阵求解 MATLAB 脚本
% 依赖：Symbolic Math Toolbox, Control System Toolbox
clear; clc;

%% 1. 定义物理参数 (请根据 Webots 物理模型修改这些数值)
% === 轮子参数 ===
% m_w = 0.5;      % 轮子质量 (kg)
% R   = 0.15;      % 轮子半径 (m)
% I_w = 0.005;   % 轮子绕质心的转动惯量 (kg*m^2)
% 
% % === 腿部参数 (等效虚拟腿) ===
% m_l = 2.0;      % 等效腿部质量 (kg)
% I_l = 0.6;    % 腿部转动惯量 (kg*m^2)
% l_c = 0.4;      % 腿部质心到轮心的距离 (m)
% L0  = 0.8;      % 当前设定的虚拟腿长 (m) - VMC控制的腿长
% 
% % === 机体参数 ===
% m_b = 2.0;      % 机体(躯干)质量 (kg)
% I_b = 0.04;     % 机体转动惯量 (kg*m^2)
% L_b = 0.05;     % 机体质心到髋关节(虚拟腿连接点)的距离 (m)
% 
m_w = 0.228;      % 轮子质量 (kg)
R   = 0.11;      % 轮子半径 (m)
I_w = 0.0013794;   % 轮子绕质心的转动惯量 (kg*m^2)

% === 腿部参数 (等效虚拟腿) ===
m_l = 5.545;      % 等效腿部质量 (kg)
I_l = 0.1247625;    % 腿部转动惯量 (kg*m^2)
l_c = 0.15;      % 腿部质心到轮心的距离 (m)
L0  = 0.2;      % 当前设定的虚拟腿长 (m) - VMC控制的腿长

% === 机体参数 ===
m_b = 10.0;      % 机体(躯干)质量 (kg)
I_b = 0.1;     % 机体转动惯量 (kg*m^2)
L_b = 0.15;     % 机体质心到髋关节(虚拟腿连接点)的距离 (m)


g   = 9.81;     % 重力加速度 (m/^2)

%% 2. 定义符号变量 (符号推导动力学方程)
syms x dx ddx       % 轮子水平位移, 速度, 加速度
syms theta dtheta ddtheta % 机体俯仰角, 角速度, 角加速度 (绝对角度，以竖直向上为0)
syms phi dphi ddphi   % 虚拟腿与竖直方向的夹角, 角速度, 角加速度 (以竖直向上为0)
syms T_w T_p        % 系统输入：T_w 轮驱动力矩，T_p 虚拟髋关节控制力矩

% 状态向量与导数
q  = [theta; x; phi];
dq = [dtheta; dx; dphi];

%% 3. 运动学分析 (计算各质心位置与速度)
% 轮子
x_w = x;
y_w = R;
v_w_2 = dx^2; % 轮子速度平方

% 腿部质心 (假设在腿轴线上)
x_l = x + l_c * sin(phi);
y_l = R + l_c * cos(phi);
vx_l = dx + l_c * dphi * cos(phi);
vy_l = - l_c * dphi * sin(phi);
v_l_2 = vx_l^2 + vy_l^2;

% 机体质心 (在髋关节上方)
% 髋关节坐标
x_hip = x + L0 * sin(phi);
y_hip = R + L0 * cos(phi);
% 机体质心坐标
x_b = x_hip + L_b * sin(theta);
y_b = y_hip + L_b * cos(theta);
vx_b = dx + L0 * dphi * cos(phi) + L_b * dtheta * cos(theta);
vy_b = - L0 * dphi * sin(phi) - L_b * dtheta * sin(theta);
v_b_2 = vx_b^2 + vy_b^2;

%% 4. 能量分析 (动能 T 与 势能 V)
% 动能 T = 1/2*m*v^2 + 1/2*I*w^2
T_wheel = 0.5 * m_w * v_w_2 + 0.5 * I_w * (dx/R)^2;
T_leg   = 0.5 * m_l * v_l_2 + 0.5 * I_l * dphi^2;
T_body  = 0.5 * m_b * v_b_2 + 0.5 * I_b * dtheta^2;
T_total = T_wheel + T_leg + T_body;

% 势能 V = m*g*h (以地面为零势能面)
V_total = m_w * g * y_w + m_l * g * y_l + m_b * g * y_b;

% 拉格朗日函数 L = T - V
Lagrange = T_total - V_total;

%% 5. 拉格朗日方程求导 (d/dt(dL/ddq) - dL/dq = Q_nc)
% 定义广义力 (非保守力作功)
% T_w 作用在轮子(影响x)和腿(影响phi); T_p 作用在腿(影响phi)和机体(影响theta)
Q_theta = T_p;
Q_x     = T_w / R;
Q_phi   = -T_p - T_w;
Q_F     = [Q_theta; Q_x; Q_phi];

% 推导动力学质量矩阵 M 和 非线性项 C+G
disp('正在推导符号动力学方程...');
for i = 1:3
    % dL / d(dq_i)
    dL_ddq(i,1) = diff(Lagrange, dq(i));
    % d/dt (dL / d(dq_i)) 展开
    dt_dL_ddq(i,1) = diff(dL_ddq(i,1), x)*dx + diff(dL_ddq(i,1), dx)*ddx + ...
                     diff(dL_ddq(i,1), theta)*dtheta + diff(dL_ddq(i,1), dtheta)*ddtheta + ...
                     diff(dL_ddq(i,1), phi)*dphi + diff(dL_ddq(i,1), dphi)*ddphi;
    % dL / dq_i
    dL_dq(i,1) = diff(Lagrange, q(i));
    
    % 拉格朗日方程
    Eq(i,1) = dt_dL_ddq(i,1) - dL_dq(i,1) - Q_F(i,1);
end

% 提取 M * ddq + C = 0 中的 M 和 C
ddq = [ddtheta; ddx; ddphi];
M_sym = jacobian(Eq, ddq);
C_sym = simplify(Eq - M_sym * ddq);

%% 6. 在平衡点线性化 (x_eq = 0, dq_eq = 0, q_eq = 0)
disp('正在平衡点处线性化计算A, B矩阵...');

% 设定平衡点：直立静止状态
eq_vars = [theta, dtheta, dx, phi, dphi];
eq_vals = [0, 0, 0, 0, 0];

% 先求符号雅可比矩阵 (对变量求导)！！！
dC_dq_sym = jacobian(C_sym, q);
dC_ddq_sym = jacobian(C_sym, dq);

% 然后再代入平衡点的值转换为数值矩阵
M_num = double(subs(M_sym, eq_vars, eq_vals));
K_q   = double(subs(dC_dq_sym, eq_vars, eq_vals));
K_dq  = double(subs(dC_ddq_sym, eq_vars, eq_vals));

% 将广义力分离出输入 u = [T_w; T_p]
B_u_sym = jacobian(Q_F, [T_w, T_p]);
B_u   = double(subs(B_u_sym, eq_vars, eq_vals));

% 构建状态空间方程 dx = A*x + B*u
% 状态 X = [theta; dtheta; x; dx; phi; dphi] (匹配 C 代码中的6个变量)
A = zeros(6,6);
B = zeros(6,2);

% A矩阵
A(1,2) = 1; 
A(3,4) = 1;
A(5,6) = 1;
% 动力学方程化简为：M * ddq + K_q * q + K_dq * dq = B_u * u
% 即：ddq = -inv(M)*K_q * q - inv(M)*K_dq * dq + inv(M)*B_u * u
temp_A_q = -M_num \ K_q;
temp_A_dq = -M_num \ K_dq;
A(2, [1,3,5]) = temp_A_q(1, :); A(2, [2,4,6]) = temp_A_dq(1, :);
A(4, [1,3,5]) = temp_A_q(2, :); A(4, [2,4,6]) = temp_A_dq(2, :);
A(6, [1,3,5]) = temp_A_q(3, :); A(6, [2,4,6]) = temp_A_dq(3, :);

% B矩阵 (ddq = inv(M)*B_u * u)
temp_B = M_num \ B_u;
B(2, :) = temp_B(1, :);
B(4, :) = temp_B(2, :);
B(6, :) = temp_B(3, :);

disp('A = ');
disp(A);
disp('B = ');
disp(B);

eig_A = eig(A);
disp('开环极点：');
disp(eig_A);

% 检查系统可控性 (可选, 确保 A,B 矩阵没有问题)
if rank(ctrb(A,B)) < 6
    warning('系统不可控！请检查动力学参数');
end
%% 7. LQR 参数计算
disp('计算 LQR 反馈矩阵 K...');
% Q 和 R 权重矩阵 (需根据实际仿真效果反复调参)
% 状态权重顺序对应: [theta, dtheta, x, dx, phi, dphi]
Q = diag([500, 1, 1, 100, 10000, 1]); 

% 控制输出权重对应: [T_w (轮), T_p (髋)]
R = diag([0.25, 1]); 

% 求解离散或连续 LQR
% K 矩阵尺寸应为 2x6
K = lqr(A, B, Q, R);

disp('-----------------------------------------');
disp('LQR 反馈矩阵 K (连续域):');
disp(K);

%% (可选) 如果你的控制周期较大(如64ms)，建议使用离散LQR (dlqr)
Ts = 0.002; % 64ms Webots TIME_STEP
sys = ss(A, B, eye(6), zeros(6,2));
sys_d = c2d(sys, Ts, 'zoh');
K_discrete = dlqr(sys_d.A, sys_d.B, Q, R);

disp('-----------------------------------------');
disp('LQR 反馈矩阵 K (离散域 dlqr，适合直接填入 C 代码):');
disp(K_discrete);