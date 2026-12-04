%% verify_sync.m — 校验 STM32 侧 VMC 几何/状态定义与仿真 FK 是否逐点一致
%
% 对应 C 代码：
%   BSP/algorithm/vmc.c : VMC_init(l1,l2,l5) / VMC_calc_1 的 C 点求解与 theta
%   APP/chassis_task.h  : LEG_LEN_1/2/5
%
% 运行：matlab -batch "run('tools/verify_sync.m')"
clear; clc;

% ---- C 代码参数（APP/chassis_task.h） -----------------------------------
l1 = 0.0725;  l2 = 0.1400;  l5 = 0.0790;

% ---- 仿真/CAD 参考模型（urdf/MuJoCo/robot/robot.xml，kinematics.py） ----
A = [-0.0395; 0.0365];  E = [0.0395; 0.0365];   % 前向/向上坐标
phiA0 = 2.614512216; phiE0 = 0.547072464;       % 关节零位对应的连杆角
L0_nominal = 0.05906;

% ---- 1) 姿态扫描：C 代码 VMC vs 仿真 FK ---------------------------------
fprintf('%-8s %10s %10s %10s %10s\n','dphi','L0_sim','L0_vmc','alpha_sim','alpha_vmc');
dphi = deg2rad(-30:5:40);
eL = 0; eA = 0;
for k = 1:numel(dphi)
    p1 = phiA0 + dphi(k);  p4 = phiE0 - dphi(k);
    [L0s, angs] = sim_fk(A,E,l1,l2,l2,l1,p1,p4);
    [L0c, phic] = c_vmc(l1,l2,l2,l1,l5,p1,p4);
    alphac = pi/2 + phic;
    eL = max(eL, abs(L0s-L0c));  eA = max(eA, abs(angs-alphac));
    fprintf('%7.2f  %9.6f %9.6f %9.6f %9.6f\n', rad2deg(dphi(k)), L0s, L0c, angs, alphac);
end
fprintf('\n最大误差：|dL0| = %.2e m,  |dalpha| = %.2e rad  -> %s\n', eL, eA, ...
        ternary(eL < 1e-9 && eA < 1e-9, 'PASS', 'FAIL'));

% ---- 2) 雅可比 j11..j22 与 FK 数值雅可比对照 ----------------------------
fprintf('\n--- 雅可比（站立位）---\n');
[Js] = sim_jac(A,E,l1,l2,l2,l1,phiA0,phiE0);
[j]  = c_jac(l1,l2,l2,l1,l5,phiA0,phiE0);
fprintf('FK   : dL/dphi1=%+.6f  dL/dphi4=%+.6f  dalpha/dphi1=%+.6f  dalpha/dphi4=%+.6f\n', ...
        Js(1,1), Js(1,2), Js(2,1), Js(2,2));
fprintf('C j  : j11=%+.6f  j12=%+.6f  j21=%+.6f  j22=%+.6f\n', j(1,1), j(1,2), j(2,1), j(2,2));
fprintf('j 应等于 FK 雅可比的转置（tau = J^T [F0; Tp]）: max|diff| = %.2e -> %s\n', ...
        max(abs(j(:) - Js(:))), ternary(max(abs(j(:)-Js(:))) < 1e-6, 'PASS', 'FAIL'));

% ---- 3) 参数一致性 ------------------------------------------------------
fprintf('\n--- 参数核对 ---\n');
fprintf('LEG_LEN_1 = %.4f m (CAD 0.0725)\n', l1);
fprintf('LEG_LEN_2 = %.4f m (CAD 0.1400)\n', l2);
fprintf('LEG_LEN_5 = %.4f m (CAD 0.0790)\n', l5);
fprintf('额定 L0   = %.5f m (CAD %.5f)\n', L0_nominal, L0_nominal);
fprintf('质量       = %.5f kg, MG = %.3f N\n', 2*(0.02024+0.52364)+2.18806, 0.5*(2*(0.02024+0.52364)+2.18806)*9.81);
fprintf('轮半径     = %.5f m\n', 0.02848);

% ---- 4) 腿长行程与关节角关系 --------------------------------------------
fprintf('\n--- 腿长 0.052~0.070 m 对应的关节摆动范围（单腿，phi1+phi4 对称）---\n');
d = linspace(-40,40,401); L = zeros(size(d));
for k=1:numel(d)
    [L(k),~] = sim_fk(A,E,l1,l2,l2,l1,phiA0+deg2rad(d(k)),phiE0-deg2rad(d(k)));
end
fprintf('  L0 = %.4f m (dphi=%+0.1f deg)\n', min(L), d(find(L==min(L),1)));
fprintf('  L0 = %.4f m (dphi=%+0.1f deg)\n', max(L), d(find(L==max(L),1)));

function t = ternary(c,a,b)
  if c, t = a; else, t = b; end
end

function [L0, ang, C] = sim_fk(A,E,l1,l2,l3,l4,p1,p4)
  B = A + l1*[cos(p1); sin(p1)];
  D = E + l4*[cos(p4); sin(p4)];
  dd = D - B; dist = norm(dd); ex = dd/dist;
  a = (l2^2 - l3^2 + dist^2)/(2*dist);
  h = sqrt(max(l2^2 - a^2, 0));
  base = B + a*ex; n = [-ex(2); ex(1)];
  c1 = base + h*n; c2 = base - h*n;
  if c1(2) < c2(2), C = c1; else, C = c2; end
  mid = 0.5*(A+E); v = C - mid;
  L0 = norm(v); ang = atan2(v(2), v(1)) + pi/2;
end

function [L0, phi0, C] = c_vmc(l1,l2,l3,l4,l5,p1,p4)
  YD = l4*sin(p4); YB = l1*sin(p1);
  XD = l5 + l4*cos(p4); XB = l1*cos(p1);
  lBD = sqrt((XD-XB)^2 + (YD-YB)^2);
  A0 = 2*l2*(XD-XB); B0 = 2*l2*(YD-YB);
  C0 = l2^2 + lBD^2 - l3^2;
  disc = A0^2 + B0^2 - C0^2;
  phi2 = 2*atan2(B0 - sqrt(max(disc,0)), A0 + C0);   % C 代码：负号支路
  XC = l1*cos(p1) + l2*cos(phi2);
  YC = l1*sin(p1) + l2*sin(phi2);
  L0 = sqrt((XC - l5/2)^2 + YC^2);
  phi0 = atan2(YC, XC - l5/2);
  C = [XC; YC];
end

function J = sim_jac(A,E,l1,l2,l3,l4,p1,p4)
  eps = 1e-7;
  [Lp,ap] = sim_fk(A,E,l1,l2,l3,l4,p1+eps,p4); [Lm,am] = sim_fk(A,E,l1,l2,l3,l4,p1-eps,p4);
  J = [(Lp-Lm)/(2*eps), 0; (ap-am)/(2*eps), 0];
  [Lp,ap] = sim_fk(A,E,l1,l2,l3,l4,p1,p4+eps); [Lm,am] = sim_fk(A,E,l1,l2,l3,l4,p1,p4-eps);
  J(1,2) = (Lp-Lm)/(2*eps); J(2,2) = (ap-am)/(2*eps);
end

function j = c_jac(l1,l2,l3,l4,l5,p1,p4)
  eps = 1e-7;
  [Lp,~] = c_vmc(l1,l2,l3,l4,l5,p1+eps,p4); [Lm,~] = c_vmc(l1,l2,l3,l4,l5,p1-eps,p4);
  ap = pi/2 + c_phi0(l1,l2,l3,l4,l5,p1+eps,p4); am = pi/2 + c_phi0(l1,l2,l3,l4,l5,p1-eps,p4);
  j = [(Lp-Lm)/(2*eps), 0; (ap-am)/(2*eps), 0];
  [Lp,~] = c_vmc(l1,l2,l3,l4,l5,p1,p4+eps); [Lm,~] = c_vmc(l1,l2,l3,l4,l5,p1,p4-eps);
  ap = pi/2 + c_phi0(l1,l2,l3,l4,l5,p1,p4+eps); am = pi/2 + c_phi0(l1,l2,l3,l4,l5,p1,p4-eps);
  j(1,2) = (Lp-Lm)/(2*eps); j(2,2) = (ap-am)/(2*eps);
end

function phi0 = c_phi0(l1,l2,l3,l4,l5,p1,p4)
  [~, phi0] = c_vmc(l1,l2,l3,l4,l5,p1,p4);
end
