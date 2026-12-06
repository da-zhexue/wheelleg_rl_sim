%% lqr_design_real.m — 用真机（SolidWorks / 仿真 MJCF）参数重新求解 LQR 增益
%
% 用途：这是 STM32 侧 APP/chassis_task.c 里 LQR_K[12] 的唯一数据源。
%       参数与仿真 wheelleg_rlsim/src/lqr/lqr_design.m 完全一致，
%       求解完成后按本工程的符号约定转换成可直接写入 C 的 12 个数。
%
% 运行：matlab -batch "run('tools/lqr_design_real.m')"
% 依赖：Symbolic Math Toolbox、Control System Toolbox
%
% 约定：
%   平面模型状态 X = [theta_body, dtheta, x, dx, phi_leg, dphi]
%     theta_body : 机体俯仰（前倾为正）
%     phi_leg    : 虚拟腿相对竖直的摆角（前摆为正）
%   输入 u = [T_wheel, T_hip]
%   controller.py 的控制律 T = -K_sim * err，
%     err = [腿摆角+俯仰, 角速度, x误差, v误差, 俯仰, 俯仰角速度]
%   本工程 LQR_Calc() 为 T = +K * err，且 pitch = ins.Roll（低头为正），
%   所以写入 C 的 K = -K_sim，并把俯仰两列取反。
clear; clc; close all;

%% 1. 真机参数（来自 urdf/MuJoCo/robot/robot.xml，单位 kg / m / kg*m^2）
p.m_w = 0.02024;    % 单个轮子质量
p.R   = 0.02848;    % 轮半径
p.I_w = 1.205e-5;   % 轮子绕轴转动惯量
p.m_l = 0.52364;    % 单腿等效质量（大腿+小腿+轮毂电机）
p.I_l = 6.3129e-4;  % 单腿绕质心转动惯量
p.l_c = 0.00582;    % 单腿质心到轮心距离
p.L0  = 0.05906;    % 额定虚拟腿长（髋心到轮心）
p.m_b = 2.18806;    % 机体质量
p.I_b = 0.0131198;  % 机体转动惯量
p.L_b = -0.00205;   % 机体质心相对髋关节沿机体上方向
p.g   = 9.81;
p.Q   = diag([500 1 1 100 0.01 0.01]);   % [theta dtheta x dx phi dphi]
p.Rw  = diag([0.25 1]);                  % [T_w T_p]
p.Ts  = 0.002;                           % 控制周期 2 ms

[A, B, K, Kd, M] = planar_lqr(p);

fprintf('A =\n'); disp(A);
fprintf('B =\n'); disp(B);
fprintf('开环极点 =\n'); disp(eig(A).');
fprintf('闭环极点 =\n'); disp(eig(A - B*K).');

%% 2. 与仿真 controller.py 的 K 对照
K_ctrl = K(:, [5 6 3 4 1 2]);                        % [phi dphi x dx theta dtheta]
K_sim = K_ctrl;
K_sim(:, 1:2) = -K_sim(:, 1:2);                      % 4 杆腿/俯仰极性
K_sim(:, 5:6) = -K_sim(:, 5:6);
K_py = [ 23.237897  2.182420 -1.748255 -17.840234  20.933037  2.614164
          3.831220  0.369642 -0.485697  -4.917659 -19.632040 -0.875007];
if max(abs(K_sim(:) - K_py(:))) < 1e-6
    fprintf('K_sim 与 controller.py 完全一致 (max|diff| = %.2e)\n', max(abs(K_sim(:)-K_py(:))));
else
    fprintf(2, '*** 警告：复现值与 controller.py 不一致，max|diff| = %.6e\n', max(abs(K_sim(:)-K_py(:))));
    fprintf('复现 K_sim =\n'); disp(K_sim);
end

%% 3. 转换成 C 代码的 LQR_K（T = +K*err；pitch 已由 IMU_PITCH_SIGN 统一成抬头为正）
K_c = -K_sim;
fprintf('\n--- 写入 APP/chassis_task.c 的 LQR_K ---\n');
fprintf('const fp32 LQR_K[12] = {\n');
fprintf('    %.6ff, %.6ff, %.6ff, %.6ff, %.6ff, %.6ff,  // T_w\n', K_c(1,:));
fprintf('    %.6ff, %.6ff, %.6ff, %.6ff, %.6ff, %.6ff   // T_p\n', K_c(2,:));
fprintf('};\n');

%% 4. 离散域参考（若以后把 LQR 放到与 2 ms 严格对齐的定时器里，可用 dlqr）
fprintf('\n--- 离散域 dlqr(Ts=%.0f ms) 参考（本工程用连续域 K，与仿真一致）---\n', p.Ts*1e3);
K_d_ctrl = Kd(:, [5 6 3 4 1 2]);
K_d_sim = K_d_ctrl; K_d_sim(:,1:2) = -K_d_sim(:,1:2); K_d_sim(:,5:6) = -K_d_sim(:,5:6);
K_d_c = -K_d_sim;
fprintf('const fp32 LQR_K_d[12] = {\n');
fprintf('    %.6ff, %.6ff, %.6ff, %.6ff, %.6ff, %.6ff,\n', K_d_c(1,:));
fprintf('    %.6ff, %.6ff, %.6ff, %.6ff, %.6ff, %.6ff\n', K_d_c(2,:));
fprintf('};\n');

%% 5. 关节扭矩估算（核对限幅是否合理）
fprintf('\n--- 站立平衡时各通道所需扭矩（1 deg 偏差，仅用于核对量级）---\n');
for k = 1:6
    e = zeros(6,1); e(k) = deg2rad(1);
    fprintf('  err[%d]=1deg -> T_w=%+7.3f N*m, T_p=%+7.3f N*m\n', k-1, K_c(1,:)*e, K_c(2,:)*e);
end

%% ------------------------------------------------------------------------
function [A,B,K,Kd,Mnum] = planar_lqr(p)
% 与 lqr_design.m 相同的拉格朗日建模，输入换成结构体
syms x dx ddx theta dtheta ddtheta phi dphi ddphi T_w T_p real
q = [theta; x; phi]; dq = [dtheta; dx; dphi];

x_w = x; y_w = p.R; v_w_2 = dx^2;
x_l = x + p.l_c*sin(phi); y_l = p.R + p.l_c*cos(phi);
vx_l = dx + p.l_c*dphi*cos(phi); vy_l = -p.l_c*dphi*sin(phi); v_l_2 = vx_l^2 + vy_l^2;
x_hip = x + p.L0*sin(phi); y_hip = p.R + p.L0*cos(phi);
x_b = x_hip + p.L_b*sin(theta); y_b = y_hip + p.L_b*cos(theta);
vx_b = dx + p.L0*dphi*cos(phi) + p.L_b*dtheta*cos(theta);
vy_b = -p.L0*dphi*sin(phi) - p.L_b*dtheta*sin(theta); v_b_2 = vx_b^2 + vy_b^2;

T = 0.5*p.m_w*v_w_2 + 0.5*p.I_w*(dx/p.R)^2 + 0.5*p.m_l*v_l_2 + 0.5*p.I_l*dphi^2 ...
  + 0.5*p.m_b*v_b_2 + 0.5*p.I_b*dtheta^2;
V = p.m_w*p.g*y_w + p.m_l*p.g*y_l + p.m_b*p.g*y_b;
Lag = T - V;
Q_F = [T_p; T_w/p.R; -T_p - T_w];

for i = 1:3
    dL_ddq = diff(Lag, dq(i));
    dt_dL = diff(dL_ddq,x)*dx + diff(dL_ddq,dx)*ddx + diff(dL_ddq,theta)*dtheta + ...
            diff(dL_ddq,dtheta)*ddtheta + diff(dL_ddq,phi)*dphi + diff(dL_ddq,dphi)*ddphi;
    Eq(i,1) = dt_dL - diff(Lag,q(i)) - Q_F(i);
end
ddq = [ddtheta; ddx; ddphi];
Ms = jacobian(Eq, ddq); Cs = simplify(Eq - Ms*ddq);
eqv = [theta dtheta dx phi dphi]; eq0 = [0 0 0 0 0];
Mnum = double(subs(Ms, eqv, eq0));
Kq = double(subs(jacobian(Cs,q), eqv, eq0));
Kdq = double(subs(jacobian(Cs,dq), eqv, eq0));
Bu = double(subs(jacobian(Q_F,[T_w T_p]), eqv, eq0));

A = zeros(6); B = zeros(6,2);
A(1,2)=1; A(3,4)=1; A(5,6)=1;
tq = -Mnum\Kq; tdq = -Mnum\Kdq; tB = Mnum\Bu;
A(2,[1 3 5])=tq(1,:); A(2,[2 4 6])=tdq(1,:);
A(4,[1 3 5])=tq(2,:); A(4,[2 4 6])=tdq(2,:);
A(6,[1 3 5])=tq(3,:); A(6,[2 4 6])=tdq(3,:);
B(2,:)=tB(1,:); B(4,:)=tB(2,:); B(6,:)=tB(3,:);
K = lqr(A,B,p.Q,p.Rw);
sysd = c2d(ss(A,B,eye(6),zeros(6,2)), p.Ts, 'zoh');
Kd = dlqr(sysd.A, sysd.B, p.Q, p.Rw);
end
