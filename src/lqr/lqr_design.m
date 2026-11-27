% Wheel-leg LQR design for the MuJoCo model (urdf/MuJoCo/robot/robot.xml).
% Adapted from E:\Download\RM\wheelleg_dm\wheelleg.m with parameters measured
% from the MJCF model (planar 3-body equivalent: wheel + virtual leg + body).
clear; clc;

%% 1. Physical parameters measured from the MJCF model
% === wheel (wheel_link, spinning about its axle) ===
m_w = 0.02024;      % wheel mass (kg)
R   = 0.02848;      % wheel radius (m)
I_w = 1.205e-5;     % wheel inertia about the axle (kg*m^2)

% === leg (thighs + calves + wheel motor bodies, one side) ===
m_l = 0.52364;      % equivalent leg mass (kg)
I_l = 6.3129e-4;    % leg inertia about its COM (kg*m^2)
l_c = 0.00582;      % leg COM above the wheel centre (m)
L0  = 0.05906;      % nominal virtual leg length, hip to wheel (m)

% === body (base_link) ===
m_b = 2.18806;      % body mass (kg)
I_b = 0.0131198;    % body inertia about its COM (kg*m^2)
L_b = -0.00205;     % body COM relative to the hip, along body up axis (m)

g   = 9.81;         % gravity

%% 2. Symbols (same derivation as the reference script)
syms x dx ddx
syms theta dtheta ddtheta
syms phi dphi ddphi
syms T_w T_p

q  = [theta; x; phi];
dq = [dtheta; dx; dphi];

%% 3. Kinematics
x_w = x;
y_w = R;
v_w_2 = dx^2;

x_l = x + l_c * sin(phi);
y_l = R + l_c * cos(phi);
vx_l = dx + l_c * dphi * cos(phi);
vy_l = - l_c * dphi * sin(phi);
v_l_2 = vx_l^2 + vy_l^2;

x_hip = x + L0 * sin(phi);
y_hip = R + L0 * cos(phi);
x_b = x_hip + L_b * sin(theta);
y_b = y_hip + L_b * cos(theta);
vx_b = dx + L0 * dphi * cos(phi) + L_b * dtheta * cos(theta);
vy_b = - L0 * dphi * sin(phi) - L_b * dtheta * sin(theta);
v_b_2 = vx_b^2 + vy_b^2;

%% 4. Energy
T_wheel = 0.5 * m_w * v_w_2 + 0.5 * I_w * (dx/R)^2;
T_leg   = 0.5 * m_l * v_l_2 + 0.5 * I_l * dphi^2;
T_body  = 0.5 * m_b * v_b_2 + 0.5 * I_b * dtheta^2;
T_total = T_wheel + T_leg + T_body;

V_total = m_w * g * y_w + m_l * g * y_l + m_b * g * y_b;
Lagrange = T_total - V_total;

%% 5. Lagrange equations
Q_theta = T_p;
Q_x     = T_w / R;
Q_phi   = -T_p - T_w;
Q_F     = [Q_theta; Q_x; Q_phi];

for i = 1:3
    dL_ddq(i,1) = diff(Lagrange, dq(i));
    dt_dL_ddq(i,1) = diff(dL_ddq(i,1), x)*dx + diff(dL_ddq(i,1), dx)*ddx + ...
                     diff(dL_ddq(i,1), theta)*dtheta + diff(dL_ddq(i,1), dtheta)*ddtheta + ...
                     diff(dL_ddq(i,1), phi)*dphi + diff(dL_ddq(i,1), dphi)*ddphi;
    dL_dq(i,1) = diff(Lagrange, q(i));
    Eq(i,1) = dt_dL_ddq(i,1) - dL_dq(i,1) - Q_F(i,1);
end

ddq = [ddtheta; ddx; ddphi];
M_sym = jacobian(Eq, ddq);
C_sym = simplify(Eq - M_sym * ddq);

%% 6. Linearise at upright equilibrium
eq_vars = [theta, dtheta, dx, phi, dphi];
eq_vals = [0, 0, 0, 0, 0];

M_num = double(subs(M_sym, eq_vars, eq_vals));
K_q   = double(subs(jacobian(C_sym, q), eq_vars, eq_vals));
K_dq  = double(subs(jacobian(C_sym, dq), eq_vars, eq_vals));
B_u   = double(subs(jacobian(Q_F, [T_w, T_p]), eq_vars, eq_vals));

A = zeros(6,6);
B = zeros(6,2);
A(1,2) = 1; A(3,4) = 1; A(5,6) = 1;
tmp_A_q  = -M_num \ K_q;
tmp_A_dq = -M_num \ K_dq;
A(2, [1,3,5]) = tmp_A_q(1, :);  A(2, [2,4,6]) = tmp_A_dq(1, :);
A(4, [1,3,5]) = tmp_A_q(2, :);  A(4, [2,4,6]) = tmp_A_dq(2, :);
A(6, [1,3,5]) = tmp_A_q(3, :);  A(6, [2,4,6]) = tmp_A_dq(3, :);
tmp_B = M_num \ B_u;
B(2, :) = tmp_B(1, :); B(4, :) = tmp_B(2, :); B(6, :) = tmp_B(3, :);

disp('A = '); disp(A);
disp('B = '); disp(B);
disp('open loop poles: '); disp(eig(A));
if rank(ctrb(A,B)) < 6
    warning('system not controllable');
end

%% 7. LQR weights (state order: [theta_body, dtheta, x, dx, phi_leg, dphi])
% The leg-angle state phi is only weakly actuated on this (closed 4-bar) leg,
% so it is weighted lightly compared with the reference script.
Q = diag([500, 1, 1, 100, 0.01, 0.01]);
Rw = diag([0.25, 1]);

K = lqr(A, B, Q, Rw);
disp('--- K (continuous, order [theta,dtheta,x,dx,phi,dphi]) ---');
disp(K);

% control-side order: [phi_leg, dphi, x, dx, theta_body, dtheta]
K_ctrl = K(:, [5 6 3 4 1 2]);
disp('--- K reordered to [phi,dphi,x,dx,theta,dtheta] ---');
disp(K_ctrl);

Ts = 0.002;
sys = ss(A, B, eye(6), zeros(6,2));
sys_d = c2d(sys, Ts, 'zoh');
K_d = dlqr(sys_d.A, sys_d.B, Q, Rw);
K_d_ctrl = K_d(:, [5 6 3 4 1 2]);
disp('--- K discrete (Ts=2ms), control order ---');
disp(K_d_ctrl);

disp('--- python literal (control order) ---');
fprintf('K = np.array([\n');
fprintf('    [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f],\n', K_ctrl(1,:));
fprintf('    [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f],\n', K_ctrl(2,:));
fprintf('])\n');

% Polarity for the MuJoCo model (the polarity step of the reference readme):
% the measured pitch is positive nose-up while the planar model counts a
% forward lean as positive, and the leg-angle channel of this closed 4-bar leg
% reacts with the opposite sign to the planar model.  Both columns are negated.
K_mjcf = K_ctrl;
K_mjcf(:, 1:2) = -K_mjcf(:, 1:2);
K_mjcf(:, 5:6) = -K_mjcf(:, 5:6);
disp('--- K for the MuJoCo controller (leg/pitch polarity applied) ---');
disp(K_mjcf);
fprintf('K = np.array([\n');
fprintf('    [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f],\n', K_mjcf(1,:));
fprintf('    [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f],\n', K_mjcf(2,:));
fprintf('])\n');
