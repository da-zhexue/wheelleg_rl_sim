#ifndef DAMIAO_CHASSISL_TASK_H
#define DAMIAO_CHASSISL_TASK_H
#include "typedef.h"
#include "vmc.h"
#include "pid.h"
#include "IMU/INS/ins.h"
#include "motor/RS/rs02.h"
#include "motor/VESC/vesc.h"
#include "DBUS/ps2.h"
#include "VOFA/vofa.h"
#include "VOFA/vofa_usb.h"

#define RC_V_COE 0.002f
#define RC_TURN_COE 0.000003f
#define RC_ROLL_COE 0.000001f
#define RC_LEG_COE 0.00015f

/* PS2 手柄按键映射：圈（○）启动，叉（×）停止，RT（R2）触发一次跳跃 */
#define RC_KEY_START PSB_RED  // 圈：按一次 start_flag 置 1
#define RC_KEY_STOP PSB_BLUE  // 叉：按一次 start_flag 清 0
#define RC_KEY_JUMP PSB_R2    // RT：按一次 jump_flag / jump_flag2 置 1

#define CHASSIS_DELAY_CNT 2.0f

/* ==================== 机器真实参数（来自 SolidWorks 模型 / 仿真） ====================
 * 数据源：wheelleg_rlsim/urdf/MuJoCo/robot/robot.xml（由整机 CAD 导出）
 *         wheelleg_rlsim/src/lqr/lqr_design.m、controller.py
 *
 * 四杆腿几何（m）：大腿 0.0725、小腿 0.1400、两髋关节前后间距 0.0790；
 * 虚拟腿长 L0 的机械行程 0.052 ~ 0.070 m，CAD 站立位 0.0584 m；
 * 轮半径 0.02848 m（57 mm 轮径），整机质量 3.27582 kg（单腿承重 16.07 N）。
 */
#define LEG_LEN_1 0.0725f // 大腿长度（髋 -> 膝），单位为m
#define LEG_LEN_2 0.1400f // 小腿长度（膝 -> 轮心），单位为m
#define LEG_LEN_5 0.0790f // 同一腿两个髋关节 A/E 的前后间距，单位为m
#define MG (0.5f * 3.27582f * 9.81f) // 总质量除以2乘以重力加速度，单位为N

#define V_COE 1.0f // 速度前馈系数（仿真里直接使用 v_set，不额外缩放）
#define PITCH_OFFSET 0.0f // 平衡点俯仰偏置（仿真 PITCH_COMPENSATION = 0，实车重心偏了再调）
/* 俯仰角符号：把 ins.Roll 统一成“抬头为正”（仿真 controller.py 的约定）。
 * 默认 -1 表示 ins.Roll 低头为正；若上车发现俯仰反馈方向相反，改成 +1.0f。 */
#define IMU_PITCH_SIGN (-1.0f)

#define ROLL_LIMIT 0.4f
#define LEG_LEN_MAX 0.070f // 四杆腿虚拟腿长机械上限，单位为m
#define LEG_LEN_MIN 0.052f // 四杆腿虚拟腿长机械下限，单位为m
#define WHEEL_TORCH_LIMIT 0.8f // 轮端扭矩限幅，单位为N*m，与仿真的 MAX_WHEEL_TORQUE 一致（硬件 VESC 50A 限流约 1.77 N*m）
#define F0_TORCH_LIMIT 100.0f // VMC计算得到的F0的扭矩限制
#define JOINT_TORCH_LIMIT_DEFAULT 2.0f // 关节电机扭矩限制的默认值，单位为N*m，与仿真的 MAX_HIP_TORQUE 一致（RS02 峰值 17 N*m）
#define JOINT_TORCH_LIMIT_JUMP 6.0f // 跳跃时的关节扭矩限制，单位为N*m（RS02 额定 6 N*m）
#define DEFAULT_LEG_LEN 0.0584f // 默认腿长，单位为m（CAD 站立位）

#define JUMP_1_LEG_LEN 0.0530f // 跳跃第一阶段压缩时的腿长，单位为m
#define JUMP_1_LEG_BOUNDER 0.0550f // 跳跃第一阶段认为压缩完成时腿长的边界值，单位为m
#define JUMP_2_LEG_LEN 0.0670f // 跳跃第二阶段伸展时的腿长，单位为m
#define JUMP_2_LEG_BOUNDER 0.0620f // 跳跃第二阶段认为伸展完成时腿长的边界值，单位为m
#define JUMP_3_LEG_LEN 0.0540f // 跳跃第三阶段恢复时的腿长，单位为m
#define JUMP_3_LEG_BOUNDER 0.0560f // 跳跃第三阶段认为恢复完成时腿长的边界值，单位为m

#define CHASSIS_CTRL_LOOP 1

typedef struct
{
    fp32 v_set; // 期望速度，单位为m/s
    fp32 x_set; // 期望位置，单位为m

    fp32 turn_set; // 期望yaw角，单位为rad
    fp32 roll_set; // 期望roll角，单位为rad

    fp32 phi_set; // 这个数只在右腿LQR计算用到，左腿没有，并且没人给它赋值，hyw？
    fp32 theta_set;

    fp32 leg_set; // 期望腿长，单位为m
    fp32 last_leg_set;

    fp32 v_filter; // 速度滤波后的值，单位为m/s
    fp32 x_filter; // 位置滤波后的值，单位为m

    fp32 pitchL, pitchR;
    fp32 pitchgyroL, pitchgyroR;
    fp32 roll;
    fp32 total_yaw;
    fp32 theta_err; // 两腿夹角误差

    fp32 turn_T;//yaw轴补偿
    fp32 roll_f0;//roll轴补偿

    fp32 leg_tp;//防劈叉补偿

    uint8_t start_flag;//启动标志

    uint8_t jump_flag;//右腿跳跃标志
    uint8_t jump_flag2;//左腿跳跃标志

    uint8_t prejump_flag;//预跳跃标志
    uint8_t recover_flag;//一种情况下的倒地自起标志

    uint8_t left_flag;//左腿离地标志
    uint8_t right_flag;//右腿离地标志

    fp32 left_T[2], right_T[2];
} chassis_ctrl_t;

typedef struct
{
    chassis_ctrl_t ctrl;

    vmc_leg_t *vmc_l; // 左腿VMC计算器
    vmc_leg_t *vmc_r; // 右腿VMC计算器
    pid_t leg_l_pid, leg_r_pid, tp_pid, turn_pid, roll_pid; // 腿长、防劈叉、转向、横滚的PID控制器

    INS_t *ins;
    ps2_instance *ps2;

    vofa_t *vofa;
    vofa_usb_t *vofa_usb;

    vesc_instance_t *wheel_motor_left;
    vesc_instance_t *wheel_motor_right;
    rs02_instance *joint_motor_left[2];
    rs02_instance *joint_motor_right[2];

    uint8_t init;
} chassis_t;

void chassisL_task(void *argument);
void chassisR_task(void *argument);

#endif //DAMIAO_CHASSISL_TASK_H