%% vmc_geom_demo.m — 复算 vmc.c::VMC_calc_1() 的几何量，画 phi0 / alpha / theta 的定义图
%
% 目的：用与固件逐行一致的公式（BSP/algorithm/vmc.c 第 22~43 行）复算
%   L0, phi0, alpha = pi/2 - phi0, theta = pi/2 - pitch - phi0
% 并输出一张定义图，说明这几个量到底量的是哪个角。
%
% 坐标系与 vmc.c 完全一致：X 向前，Y 向下（所以站立时 phi0 ≈ +90°）。
%
% 运行：matlab -batch "run('tools/vmc_geom_demo.m')"

clear; clc; close all;

l1 = 0.0725;  l2 = 0.1400;  l3 = l2;  l4 = l1;  l5 = 0.0790;

% 站立位（由 vmc.c 的 FK 反解得到的一组合法关节角，L0 ≈ 0.059 m）
phi1_0 = -2.6126;
phi4_0 = -0.5290;

%% 1. 数值核对：静止站立 / 前摆 / 后摆
fprintf('%-8s %-10s %-10s %-12s %-10s %-10s\n', 'dphi', 'L0[m]', 'phi0[deg]', 'alpha[deg]', 'theta(0)', 'theta(5deg)');
for d = [-0.20, 0.0, 0.20]
    s = leg_fk(phi1_0 + d, phi4_0 + d, l1, l2, l3, l4, l5);
    pitch = deg2rad(5);
    fprintf('%-8.2f %-10.4f %-10.2f %-12.2f %-10.4f %-10.4f\n', d, s.L0, ...
        rad2deg(s.phi0), rad2deg(s.alpha), pi/2 - s.phi0, pi/2 - pitch - s.phi0);
end
fprintf(['\n注意：alpha = pi/2 - phi0 就是"腿相对竖直、向前为正"的摆角（= 仿真 leg_angle）；\n' ...
         '      theta = pi/2 - pitch - phi0，pitch = 0 时等于 alpha，\n' ...
         '      pitch 非零时把机身俯仰折算进世界系（pitch 取"低头为正"时 = alpha + 抬头俯仰）。\n\n']);

%% 2. 画图
s0 = leg_fk(phi1_0 + 0.20, phi4_0 + 0.20, l1, l2, l3, l4, l5);
m  = [l5/2, 0];                       % 两髋中点 M

f = figure('Color', 'w', 'Position', [100 100 1120 460]);

% ---------- 子图 1：机身坐标系里的 phi0 / alpha ----------
subplot(1, 2, 1); hold on; grid on; axis equal;
plot([s0.XB s0.XC], [s0.YB s0.YC], '-', 'Color', [.25 .45 .8], 'LineWidth', 2.2);   % B->C 小腿
plot([s0.XD s0.XC], [s0.YD s0.YC], '-', 'Color', [.25 .45 .8], 'LineWidth', 2.2);   % D->C 小腿
plot([0 s0.XB], [0 s0.YB], '-', 'Color', [.8 .35 .25], 'LineWidth', 2.2);           % A->B 大腿
plot([l5 s0.XD], [0 s0.YD], '-', 'Color', [.8 .35 .25], 'LineWidth', 2.2);          % E->D 大腿
plot([m(1) s0.XC], [m(2) s0.YC], '-', 'Color', [.15 .60 .30], 'LineWidth', 3.0);    % 虚拟腿 M->C
plot([m(1) 0.155], [0 0], 'k:');                                                    % +X 参考线

pts = [0 0; l5 0; s0.XB s0.YB; s0.XD s0.YD; s0.XC s0.YC; m(1) 0];
lab = {'A','E','B','D','C','M'};
for k = 1:6
    plot(pts(k,1), pts(k,2), 'o', 'MarkerFaceColor', [.2 .2 .2], 'MarkerSize', 6);
    text(pts(k,1) + 0.006, pts(k,2) - 0.004, lab{k}, 'FontSize', 13, 'FontWeight', 'bold');
end

% phi0 圆弧（从 +X 到腿矢量）与 alpha 圆弧（从 +Y(竖直向下) 到腿矢量）
r0 = 0.075;  t0 = linspace(0, s0.phi0, 80);
plot(m(1) + r0*cos(t0), m(2) + r0*sin(t0), '-', 'Color', [.15 .60 .30], 'LineWidth', 1.6);
r1 = 0.100;  t1 = linspace(s0.phi0, pi/2, 30);
plot(m(1) + r1*cos(t1), m(2) + r1*sin(t1), '-', 'Color', [.55 .2 .65], 'LineWidth', 1.6);

text(m(1) + 0.088, m(2) + 0.030, '\phi_0', 'Color', [.15 .60 .30], 'FontSize', 15, 'FontWeight', 'bold');
text(m(1) + 0.020, m(2) + 0.112, '\alpha', 'Color', [.55 .2 .65], 'FontSize', 15, 'FontWeight', 'bold');
text(s0.XC - 0.030, (m(2) + s0.YC)/2, 'L_0', 'Color', [.15 .60 .30], 'FontSize', 14, 'FontWeight', 'bold');
text(0.100, -0.012, 'X 前方', 'FontSize', 11);
text(m(1) - 0.020, 0.135, 'Y 向下', 'FontSize', 11);

set(gca, 'YDir', 'reverse');
xlabel('X  [m]  (前)'); ylabel('Y  [m]  (下)');
title({'① 机身坐标系 (X 前 / Y 下)：\phi_0 是腿矢量的方向角', ...
       '\alpha = \pi/2 - \phi_0 是腿相对竖直的摆角（前摆为正）'});
ylim([-0.06 0.10]); xlim([-0.01 0.17]);

% ---------- 子图 2：世界系里的 theta ----------
subplot(1, 2, 2); hold on; grid on; axis equal;
psi   = 0.26;            % 机身抬头 pitch（物理系，抬头为正）
alp   = 0.20;            % 腿相对机身的摆角
theta = psi + alp;       % 世界系腿摆角
M = [0, 0];

dl  = [sin(psi), -cos(psi)];          % 机身"向下"轴（绕俯仰轴抬头 psi）
leg = [sin(theta), -cos(theta)];      % 腿矢量（世界系）
Lr  = 0.10;

plot([0 0], [0 -Lr], 'k--', 'LineWidth', 1.3);                                             % 世界竖直
plot(M(1) + [0 Lr*dl(1)],  M(2) + [0 Lr*dl(2)],  '-', 'Color', [.8 .35 .25], 'LineWidth', 3);   % 机身轴
plot(M(1) + [0 Lr*leg(1)], M(2) + [0 Lr*leg(2)], '-', 'Color', [.15 .60 .30], 'LineWidth', 3);  % 虚拟腿

r = 0.085; a1 = linspace(-pi/2, -pi/2 + theta, 60);
plot(r*cos(a1), r*sin(a1), '-', 'Color', [.15 .60 .30], 'LineWidth', 1.6);   % theta 弧
r = 0.062; a2 = linspace(-pi/2, -pi/2 + psi, 60);
plot(r*cos(a2), r*sin(a2), '-', 'Color', [.8 .35 .25], 'LineWidth', 1.6);    % psi 弧
r = 0.115; a3 = linspace(-pi/2 + psi, -pi/2 + theta, 40);
plot(r*cos(a3), r*sin(a3), '-', 'Color', [.55 .2 .65], 'LineWidth', 1.6);    % alpha 弧

text(-0.035, -Lr*0.72, '世界竖直', 'FontSize', 11);
text(0.052, -0.118, '\theta = \alpha + \psi', 'FontSize', 15, 'FontWeight', 'bold', 'Color', [.15 .60 .30]);
text(0.012, -0.098, '\psi 俯仰', 'FontSize', 12, 'Color', [.8 .35 .25]);
text(0.070, -0.030, '\alpha 腿摆角', 'FontSize', 12, 'Color', [.55 .2 .65]);
text(-0.045, 0.012, 'M (髋中点)', 'FontSize', 11);

xlabel('x  [m]  (前)'); ylabel('z  [m]  (上)');
title({'② 世界系（物理系，抬头为正）：', ...
       '\theta 是虚拟腿相对世界竖直的倾角 = LQR 状态 1'});
xlim([-0.06 0.13]); ylim([-0.13 0.03]);

exportgraphics(f, fullfile(fileparts(mfilename('fullpath')), 'vmc_geom_demo.png'), 'Resolution', 150);
fprintf('图已保存: %s\n', fullfile(fileparts(mfilename('fullpath')), 'vmc_geom_demo.png'));

%% ---------------- 与 vmc.c 逐行一致的 FK ----------------
function s = leg_fk(phi1, phi4, l1, l2, l3, l4, l5)
    XB = l1*cos(phi1);              % vmc.c:22
    YB = l1*sin(phi1);              % vmc.c:23
    XD = l5 + l4*cos(phi4);         % vmc.c:24
    YD = l4*sin(phi4);              % vmc.c:26

    lBD = hypot(XD - XB, YD - YB);                                        % vmc.c:27
    A0 = 2*l2*(XD - XB);  B0 = 2*l2*(YD - YB);  C0 = l2^2 + lBD^2 - l3^2; % vmc.c:29-31
    disc = max(A0^2 + B0^2 - C0^2, 0);                                    % vmc.c:33
    phi2 = 2*atan2(B0 + sqrt(disc), A0 + C0);                             % vmc.c:34
    phi3 = atan2(YB - YD + l2*sin(phi2), XB - XD + l2*cos(phi2));         % vmc.c:35

    XC = l1*cos(phi1) + l2*cos(phi2);                                     % vmc.c:37
    YC = l1*sin(phi1) + l2*sin(phi2);                                     % vmc.c:38

    s.XB = XB; s.YB = YB; s.XD = XD; s.YD = YD; s.XC = XC; s.YC = YC;
    s.phi2 = phi2; s.phi3 = phi3;
    s.L0   = hypot(XC - l5/2, YC);                                        % vmc.c:40
    s.phi0 = atan2(YC, XC - l5/2);                                        % vmc.c:42
    s.alpha = pi/2 - s.phi0;                                              % vmc.c:43
end
