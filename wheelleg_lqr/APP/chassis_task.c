#include "chassis_task.h"
#include "Power_Ctrl/switch_power.h"
#include "arm_math.h"
#include "fdcan.h"
#include "lqr.h"
#include "user_lib.h"
#include "observe_task.h"
#include "dwt/bsp_dwt.h"

/* 腿长 PID：仿真 LEG_LENGTH_KP = 5000 N/m、LEG_LENGTH_KD = 100 N*s/m。
 * 本工程的 PID_calc() 微分项用“每拍误差增量”且不除 dt，所以 KD 要乘 1/dt：
 * 100 / 0.002 s = 50000。 */
const pid_config leg_pid_config = {.mode = PID_POSITION, .kp = 5000.0f, .ki = 0.0f, .kd = 50000.0f, .max_out = 100.0f, .max_iout = 0.0f, .deadzone = 0.0f, .out_limit_delta_N = 40.0f, .out_limit_delta_P = 40.0f};
const pid_config tp_pid_config = {.mode = PID_POSITION, .kp = 10.0f, .ki = 0.0f, .kd = 1.0f, .max_out = 2.0f, .max_iout = 0.0f, .deadzone = 0.0f, .out_limit_delta_N = 40.0f, .out_limit_delta_P = 40.0f};
const pid_config turn_pid_config = {.mode = PID_POSITION, .kp = 2.0f, .ki = 0.0f, .kd = 10.0f, .max_out = 0.8f, .max_iout = 0.0f, .deadzone = 0.0f, .out_limit_delta_N = 40.0f, .out_limit_delta_P = 40.0f};
const pid_config roll_pid_config = {.mode = PID_POSITION, .kp = 30.0f, .ki = 0.0f, .kd = 10.0f, .max_out = 100.0f, .max_iout = 0.0f, .deadzone = 0.0f, .out_limit_delta_N = 40.0f, .out_limit_delta_P = 40.0f};

/* =============================== LQR 反馈矩阵 ===============================
 * 数据源：仿真 wheelleg_rlsim（由整机 CAD 的真实质量/惯量/腿长求得的连续域 LQR）
 *   lqr_design.m  : A/B 由真实参数在直立点线性化
 *   controller.py : K = 2x6，T = -K_sim * err，T = [T_wheel; T_hip]
 *   err = [腿摆角+俯仰, 角速度, x误差, v误差, 俯仰角, 俯仰角速度]
 *
 * 本工程 LQR_Calc() 算的是 T = +K * err，所以 K 取 -K_sim，控制律与仿真逐位等价：
 *   err[0] = theta = alpha + pitch (alpha 腿前倾为正，pitch 抬头为正)
 *   err[1] = d_theta
 *   err[2] = x_filter - x_set
 *   err[3] = v_filter - v_set * V_COE
 *   err[4] = pitch - PITCH_OFFSET
 *   err[5] = pitch_rate
 * （pitch 的符号由 chassis_task.h 的 IMU_PITCH_SIGN 统一成抬头为正）
 *
 * 仿真原值 K_sim（供核对，与本表整体反号）：
 *   轮: [ 23.237897,  2.182420, -1.748255, -17.840234,  20.933037,  2.614164]
 *   髋: [  3.831220,  0.369642, -0.485697,  -4.917659, -19.632040, -0.875007]
 *
 * 上车前请离地验证方向：车体前倾时轮子应向前加速，后仰时轮子应向后；
 * 若某一通道方向相反，把对应一整行 6 个数同时取反即可。
 * ========================================================================== */
// const fp32 LQR_K[12] = {
//     -23.237897f, -2.182420f,  1.748255f,  17.840234f, 20.933037f, 2.614164f,  // 轮端 T_w
//      3.831220f, 0.369642f,  0.485697f,   4.917659f,  19.632040f,  0.875007f   // 髋关节 T_p
// };
// -25.1483f, -3.9164f,  1.3709f, 15.3445f, 161.6179f, 13.5250f, // 轮端 T_w
//     20.9227f, 2.3179f,  0.6141f, 6.8591f, 45.4753f,  0.9607f   // 髋关节 T_p
const fp32 LQR_K[12] = {
    -25.1483f, -0.9164f,  1.3709f, 15.3445f, 161.6179f, 13.5250f, // 轮端 T_w
     20.9227f, 2.3179f,  0.6141f, 6.8591f, 45.4753f,  0.9607f   // 髋关节 T_p
};
float LQR_K_R[12], LQR_K_L[12];

static chassis_t chassis;

void chassis_pid_init();
void chassis_init()
{
    chassis.vmc_l = Get_VMC_Leg(LEFT);
    chassis.vmc_r = Get_VMC_Leg(RIGHT);

    chassis.ps2 = Get_PS2_Ptr();
    chassis.ins = Get_INS_Ptr();

    chassis.wheel_motor_left = Get_Vesc_Ptr(0x1A);
    chassis.wheel_motor_right = Get_Vesc_Ptr(0x19);

    chassis.joint_motor_left[0] = Get_RS02_Ptr(0x02);
    chassis.joint_motor_left[1] = Get_RS02_Ptr(0x04);
    chassis.joint_motor_right[0] = Get_RS02_Ptr(0x01);
    chassis.joint_motor_right[1] = Get_RS02_Ptr(0x03);

    //chassis.vofa = Get_VOFA_Ptr();
    chassis.vofa_usb = Get_VOFA_USB_Ptr();

    for (uint8_t i = 0; i < 12; i++)
    {
        LQR_K_L[i] = LQR_K[i];
        LQR_K_R[i] = LQR_K[i];
    }
    memset(&chassis.ctrl, 0, sizeof(chassis_ctrl_t));
    chassis_pid_init();
    VMC_init(chassis.vmc_l, LEG_LEN_1, LEG_LEN_2, LEG_LEN_5);
    VMC_init(chassis.vmc_r, LEG_LEN_1, LEG_LEN_2, LEG_LEN_5);

    chassis.ctrl.leg_set = DEFAULT_LEG_LEN;

    chassis.init = 1;
}

void chassis_pid_init()
{
    PID_init(&chassis.leg_l_pid, leg_pid_config);
    PID_init(&chassis.leg_r_pid, leg_pid_config);
    PID_init(&chassis.tp_pid, tp_pid_config);
    PID_init(&chassis.turn_pid, turn_pid_config);
    PID_init(&chassis.roll_pid, roll_pid_config);
}

void chassis_feedback_update(uint8_t leg);
void chassis_rc_update();
void chassis_T_calc(uint8_t leg);
void chassis_jump(uint8_t leg);
void chassis_offground_detect(uint8_t leg);
void chassis_motor_torque_calc(uint8_t leg);
void chassis_motor_control(uint8_t leg);

void chassisL_task(void *argument)
{
    chassis_init();
    while (1)
    {
        chassis_feedback_update(LEFT);
        // chassis_rc_update(); // 手柄读帧阻塞且驱动不可重入，遥控输入统一放在右腿任务里处理
        chassis_T_calc(LEFT);
        chassis_jump(LEFT);
        // chassis_offground_detect(LEFT);
        chassis_motor_torque_calc(LEFT);
        chassis_motor_control(LEFT);
        osDelay(CHASSIS_CTRL_LOOP);
    }
}

void chassisR_task(void *argument)
{
    while (!chassis.init)
        ;
    while (1)
    {
        chassis_feedback_update(RIGHT);
        chassis_rc_update(); // 唯一的遥控输入刷新点，两个腿任务共用这里算出的 chassis.ctrl
        chassis_T_calc(RIGHT);
        chassis_jump(RIGHT);
        // chassis_offground_detect(RIGHT);
        chassis_motor_torque_calc(RIGHT);
        chassis_motor_control(RIGHT);
        osDelay(CHASSIS_CTRL_LOOP);
    }
}

void chassis_feedback_update(const uint8_t leg)
{
    if (leg == RIGHT)
    {
        chassis.vmc_r->phi4 = chassis.joint_motor_right[0]->ecd.pos + PI/2.0f;
        chassis.vmc_r->phi1 = chassis.joint_motor_right[1]->ecd.pos + PI/2.0f;

        chassis.ctrl.pitchR = IMU_PITCH_SIGN * chassis.ins->ins.Roll;
        chassis.ctrl.pitchgyroR = IMU_PITCH_SIGN * chassis.ins->ins.Gyro[1];

        chassis.ctrl.total_yaw = chassis.ins->ins.YawTotalAngle;
        chassis.ctrl.roll = chassis.ins->ins.Pitch;
        chassis.ctrl.theta_err = 0.0f - (chassis.vmc_l->theta + chassis.vmc_r->theta);

        if (chassis.ins->ins.Roll < PI/6.0f && chassis.ins->ins.Roll > -PI/6.0f) // Roll实为Pitch
        {
            chassis.ctrl.recover_flag = 0;
        }

        chassis.ctrl.v_filter = Get_Observe_Velocity();
        chassis.ctrl.x_filter += Get_Observe_Position_Delta();
    }
    else if (leg == LEFT)
    {
        chassis.vmc_l->phi1 = chassis.joint_motor_left[0]->ecd.pos + PI/2.0f;
        chassis.vmc_l->phi4 = chassis.joint_motor_left[1]->ecd.pos + PI/2.0f;
        chassis.ctrl.pitchL = 0.0f - IMU_PITCH_SIGN * chassis.ins->ins.Roll;      // 左腿与右腿镜像，俯仰取反
        chassis.ctrl.pitchgyroL = 0.0f - IMU_PITCH_SIGN * chassis.ins->ins.Gyro[1];
    }
}

void chassis_rc_update()
{
    /* Get_PS2_Ptr() 内部按 10 ms 节拍刷新手柄数据，节拍未到只返回上一次的结果。
     * 本函数只被右腿任务调用，避免两个任务并发读同一个手柄总线。 */
    /* 节拍未到直接返回上一次的结果，避免在高频调用时反复占用约 0.9 ms 的读帧时间 */
    if (DWT_GetTimeline_us() - chassis.ps2->last_poll_us >= PS2_POLL_PERIOD_US)
        PS2_Update();

    /* 按键边沿检测：last_key 记录上一次的按键值，只有“刚按下”的那一次 key_new 才非 0，
     * 按住不放不会重复触发，相邻两次相同的按键值也只算一次。 */
    static uint8_t last_key = 0;
    const uint8_t key = chassis.ps2->ps2_data.key;
    const uint8_t key_new = (key != last_key) ? key : 0;
    last_key = key;

    /* 圈（○）按一次 start_flag 置 1，叉（×）按一次清 0；初值为 0（chassis_init 中 memset 已清零） */
    if (key_new == RC_KEY_START)
        chassis.ctrl.start_flag = 1;
    else if (key_new == RC_KEY_STOP)
        chassis.ctrl.start_flag = 0;

    static uint8_t poweroff = 1;
    if (chassis.ctrl.start_flag)
    {
        if (poweroff)
        {
            Power_OUT1_ON; Power_OUT2_ON;
            osDelay(1000);
            for (uint8_t i = 0; i < 10; i++)
            {
                for (uint8_t motor = 0; motor < 2; motor++)
                {
                    rs02_enable_private(chassis.joint_motor_left[motor]);
                    osDelay(10);
                    rs02_enable_private(chassis.joint_motor_right[motor]);
                    osDelay(10);
                }
            }
        }
        poweroff = 0;
        chassis.ctrl.v_set = (fp32)chassis.ps2->ps2_data.ly * -RC_V_COE;
        chassis.ctrl.x_set += chassis.ctrl.v_set * CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000.0f;
        chassis.ctrl.turn_set += (fp32)chassis.ps2->ps2_data.lx * RC_TURN_COE;
        //chassis.ctrl.roll_set = (fp32)chassis.rc->rc_data.ch0 * RC_ROLL_COE;
        chassis.ctrl.leg_set = DEFAULT_LEG_LEN + (fp32)chassis.ps2->ps2_data.ry * RC_LEG_COE;
        float_constrain(&chassis.ctrl.roll_set, -ROLL_LIMIT, ROLL_LIMIT);
        float_constrain(&chassis.ctrl.leg_set, LEG_LEN_MIN, LEG_LEN_MAX);
        if (fabsf(chassis.ctrl.leg_set - chassis.ctrl.last_leg_set) > 0.0001f)
        {
            chassis.vmc_r->leg_flag = 1;
            chassis.vmc_l->leg_flag = 1;
        }
        chassis.ctrl.last_leg_set = chassis.ctrl.leg_set;

        /* RT（R2）按一次把两个跳跃标志置 1 一次；之后由 chassis_jump() 的状态机推进到 2、3 再清零，
         * 这里不能每周期清零，否则跳跃还没开始就被抹掉。 */
        if (key_new == RC_KEY_JUMP)
        {
            chassis.ctrl.jump_flag = 1;
            chassis.ctrl.jump_flag2 = 1;
        }
    }
    else
    {
        Power_OUT1_OFF; Power_OUT2_OFF;
        if (!poweroff)                 /* ← 关键：只在 运行→停止 的那一次执行 */
            for (uint8_t i = 0; i < 10; i++)
            {
                for (uint8_t motor = 0; motor < 2; motor++)
                {
                    rs02_disable_private(chassis.joint_motor_left[motor], 1);
                    osDelay(10);
                    rs02_disable_private(chassis.joint_motor_right[motor], 1);
                    osDelay(10);
                }
            }
        poweroff = 1;
        chassis.ctrl.v_set = 0.0f;
        chassis.ctrl.x_set = chassis.ctrl.x_filter;
        chassis.ctrl.turn_set = chassis.ctrl.total_yaw;
        chassis.ctrl.roll_set = 0.0f;
        chassis.ctrl.leg_set = DEFAULT_LEG_LEN;
        chassis.ctrl.jump_flag = 0;
        chassis.ctrl.jump_flag2 = 0;
    }
}


void chassis_T_calc(const uint8_t leg)
{
    if (leg == RIGHT)
    {
        VMC_calc_1(chassis.vmc_r, chassis.ctrl.pitchR, chassis.ctrl.pitchgyroR, CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000.0f); // 发送时还有个延时

        chassis.ctrl.turn_T = PID_calc(&chassis.turn_pid, chassis.ctrl.total_yaw, chassis.ctrl.turn_set);
        // chassis.ctrl.roll_f0 = PID_calc(&chassis.roll_pid, chassis.ctrl.roll, chassis.ctrl.roll_set);

        // 先不加
        fp32 turn_err = chassis.ctrl.turn_set - chassis.ctrl.total_yaw;
        if (turn_err > PI) turn_err -= 2.0f * PI;      // 与仿真一致：先把角度误差卷绕到 ±pi
        else if (turn_err < -PI) turn_err += 2.0f * PI;
        // chassis.ctrl.turn_T = chassis.turn_pid.Kp * turn_err - chassis.turn_pid.Kd * chassis.ins->ins.Gyro[2]; // 达妙表示这样计算更稳一点？
        // chassis.ctrl.roll_f0 = chassis.roll_pid.Kp * (chassis.ctrl.roll_set - chassis.ctrl.roll) - chassis.roll_pid.Kd * chassis.ins->ins.Gyro[0];
        // float_constrain(&chassis.ctrl.roll_f0, -chassis.roll_pid.max_out, chassis.roll_pid.max_out);
        // chassis.ctrl.leg_tp = PID_calc(&chassis.tp_pid, chassis.ctrl.theta_err, 0.0f);

        const fp32 err_right[6] = {chassis.vmc_r->theta - 0.0f, chassis.vmc_r->d_theta - 0.0f,
            chassis.ctrl.x_filter - chassis.ctrl.x_set, chassis.ctrl.v_filter - chassis.ctrl.v_set * V_COE, // 不知道为什么乘了个系数
            chassis.ctrl.pitchR - PITCH_OFFSET, chassis.ctrl.pitchgyroR - 0.0f};
        LQR_Calc(chassis.ctrl.right_T, LQR_K_R, err_right);

        chassis.ctrl.right_T[1] = chassis.ctrl.right_T[1] + chassis.ctrl.leg_tp;
        chassis.ctrl.right_T[0] = chassis.ctrl.right_T[0] + chassis.ctrl.turn_T;
        chassis.vmc_r->Tp = chassis.ctrl.right_T[1];
        float_constrain(&chassis.ctrl.right_T[0], -WHEEL_TORCH_LIMIT, WHEEL_TORCH_LIMIT);
    }
    else if (leg == LEFT)
    {
        VMC_calc_1(chassis.vmc_l, chassis.ctrl.pitchL, chassis.ctrl.pitchgyroL, CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000.0f);

        const fp32 err_left[6] = {chassis.vmc_l->theta - 0.0f, chassis.vmc_l->d_theta - 0.0f,
            chassis.ctrl.x_set - chassis.ctrl.x_filter, chassis.ctrl.v_set * V_COE - chassis.ctrl.v_filter, // 不知道为什么速度乘了个系数
            chassis.ctrl.pitchL + PITCH_OFFSET, chassis.ctrl.pitchgyroL - 0.0f};
        LQR_Calc(chassis.ctrl.left_T, LQR_K_L, err_left);

        chassis.ctrl.left_T[1] = chassis.ctrl.left_T[1] + chassis.ctrl.leg_tp;
        chassis.ctrl.left_T[0] = chassis.ctrl.left_T[0] + chassis.ctrl.turn_T;
        chassis.vmc_l->Tp = chassis.ctrl.left_T[1];
        float_constrain(&chassis.ctrl.left_T[0], -WHEEL_TORCH_LIMIT, WHEEL_TORCH_LIMIT);
    }
}

void chassis_jump(const uint8_t leg)
{
    static uint8_t jump_time = 0, jump_time2 = 0;
    if (leg == RIGHT)
    {
        if (chassis.ctrl.jump_flag == 1) // 跳跃第一阶段，压缩
        {
            chassis.vmc_r->F0 = MG / arm_cos_f32(chassis.vmc_r->theta) + PID_calc(&chassis.leg_r_pid, chassis.vmc_r->L0, JUMP_1_LEG_LEN);
            if (chassis.vmc_r->L0 < JUMP_1_LEG_BOUNDER)
                jump_time++;

            if (jump_time > 10 && jump_time2 > 10) // 双腿都压缩好了
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.jump_flag = 2;
                chassis.ctrl.jump_flag2 = 2;
            }
        }
        else if (chassis.ctrl.jump_flag == 2) // 跳跃第二阶段，伸展
        {
            chassis.vmc_r->F0 = MG / arm_cos_f32(chassis.vmc_r->theta) + PID_calc(&chassis.leg_r_pid, chassis.vmc_r->L0, JUMP_2_LEG_LEN);
            if (chassis.vmc_r->L0 > JUMP_2_LEG_BOUNDER)
                jump_time++;
            if (jump_time > 2 && jump_time2 > 2)
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.jump_flag = 3;
                chassis.ctrl.jump_flag2 = 3;
            }
        }
        else if (chassis.ctrl.jump_flag == 3) // 跳跃第三阶段，恢复
        {
            chassis.vmc_r->F0 = PID_calc(&chassis.leg_r_pid, chassis.vmc_r->L0, JUMP_3_LEG_LEN);
            chassis.ctrl.theta_set = 0.0f;
            chassis.ctrl.x_filter = 0.0f;
            chassis.ctrl.x_set = 0.0f;
            if (chassis.vmc_r->L0 < JUMP_3_LEG_BOUNDER)
                jump_time++;
            if (jump_time > 3 && jump_time2 > 3)
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.leg_set = DEFAULT_LEG_LEN;
                chassis.ctrl.last_leg_set = DEFAULT_LEG_LEN;
                chassis.ctrl.jump_flag = 0;
                chassis.ctrl.jump_flag2 = 0;
            }
        }
        else
        {
            chassis.vmc_r->F0 = PID_calc(&chassis.leg_r_pid, chassis.vmc_r->L0, chassis.ctrl.leg_set) + MG / arm_cos_f32(chassis.vmc_r->theta);
        }
    }
    else if (leg == LEFT)
    {
        if (chassis.ctrl.jump_flag == 1) // 跳跃第一阶段，压缩
        {
            chassis.vmc_l->F0 = MG / arm_cos_f32(chassis.vmc_l->theta) + PID_calc(&chassis.leg_l_pid, chassis.vmc_l->L0, JUMP_1_LEG_LEN);
            if (chassis.vmc_l->L0 < JUMP_1_LEG_BOUNDER)
                jump_time++;

            if (jump_time > 10 && jump_time2 > 10) // 双腿都压缩好了
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.jump_flag = 2;
                chassis.ctrl.jump_flag2 = 2;
            }
        }
        else if (chassis.ctrl.jump_flag == 2) // 跳跃第二阶段，伸展
        {
            chassis.vmc_l->F0 = MG / arm_cos_f32(chassis.vmc_l->theta) + PID_calc(&chassis.leg_l_pid, chassis.vmc_l->L0, JUMP_2_LEG_LEN);
            if (chassis.vmc_l->L0 > JUMP_2_LEG_BOUNDER)
                jump_time++;
            if (jump_time > 2 && jump_time2 > 2)
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.jump_flag = 3;
                chassis.ctrl.jump_flag2 = 3;
            }
        }
        else if (chassis.ctrl.jump_flag == 3) // 跳跃第三阶段，恢复
        {
            chassis.vmc_l->F0 = PID_calc(&chassis.leg_l_pid, chassis.vmc_l->L0, JUMP_3_LEG_LEN);
            chassis.ctrl.theta_set = 0.0f;
            chassis.ctrl.x_filter = 0.0f;
            chassis.ctrl.x_set = 0.0f;
            if (chassis.vmc_l->L0 < JUMP_3_LEG_BOUNDER)
                jump_time++;
            if (jump_time > 3 && jump_time2 > 3)
            {
                jump_time = 0;
                jump_time2 = 0;
                chassis.ctrl.leg_set = DEFAULT_LEG_LEN;
                chassis.ctrl.last_leg_set = DEFAULT_LEG_LEN;
                chassis.ctrl.jump_flag = 0;
                chassis.ctrl.jump_flag2 = 0;
            }
        }
        else
        {
            chassis.vmc_l->F0 = PID_calc(&chassis.leg_l_pid, chassis.vmc_l->L0, chassis.ctrl.leg_set) + MG / arm_cos_f32(chassis.vmc_l->theta);
        }
    }
}

void chassis_offground_detect(const uint8_t leg)
{
    if (leg == RIGHT)
    {
        chassis.ctrl.right_flag = ground_detection(chassis.vmc_r, chassis.ins->ins.MotionAccel_n[2]);
        if (chassis.ctrl.recover_flag == 0)
        {
            if ((chassis.ctrl.right_flag && chassis.ctrl.left_flag && chassis.vmc_r->leg_flag && chassis.ctrl.jump_flag != 1
                && chassis.ctrl.jump_flag2 != 1 && chassis.ctrl.jump_flag != 2 && chassis.ctrl.jump_flag2 != 2) || chassis.ctrl.jump_flag == 3) // 双腿都离地了，并且不是在跳跃
            {
                const fp32 err[6] = {chassis.vmc_r->theta - 0.0f, chassis.vmc_r->d_theta - 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                LQR_Calc_air(chassis.ctrl.right_T, LQR_K_R, err);
                chassis.ctrl.right_T[0] = 0.0f;
                chassis.ctrl.x_filter = 0.0f;
                chassis.ctrl.x_set = 0.0f;
                chassis.ctrl.right_T[1] = chassis.ctrl.right_T[1] + chassis.ctrl.leg_tp;
                chassis.vmc_r->Tp = chassis.ctrl.right_T[1];
            }
            else
            {
                chassis.vmc_r->leg_flag = 0;
                if (!chassis.ctrl.jump_flag)
                    chassis.vmc_r->F0 += chassis.ctrl.roll_f0;
            }
        }
        else if (chassis.ctrl.recover_flag == 1)
        {
            chassis.vmc_r->Tp = 0.0f;
            chassis.vmc_r->F0 = 0.0f;
        }
    }
    else if (leg == LEFT)
    {
        chassis.ctrl.left_flag = ground_detection(chassis.vmc_l, chassis.ins->ins.MotionAccel_n[2]);
        if (chassis.ctrl.recover_flag == 0)
        {
            if ((chassis.ctrl.right_flag && chassis.ctrl.left_flag && chassis.vmc_l->leg_flag && chassis.ctrl.jump_flag != 1
                && chassis.ctrl.jump_flag2 != 1 && chassis.ctrl.jump_flag != 2 && chassis.ctrl.jump_flag2 != 2) || chassis.ctrl.jump_flag2 == 3) // 双腿都离地了，并且不是在跳跃
            {
                const fp32 err[6] = {chassis.vmc_l->theta - 0.0f, chassis.vmc_l->d_theta - 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                LQR_Calc_air(chassis.ctrl.left_T, LQR_K_L, err);
                chassis.ctrl.left_T[0] = 0.0f;
                chassis.ctrl.x_filter = 0.0f;
                chassis.ctrl.x_set = 0.0f;
                chassis.ctrl.left_T[1] = chassis.ctrl.left_T[1] + chassis.ctrl.leg_tp;
                chassis.vmc_l->Tp = chassis.ctrl.left_T[1];
            }
            else
            {
                chassis.vmc_l->leg_flag = 0;
                if (!chassis.ctrl.jump_flag2)
                    chassis.vmc_l->F0 += chassis.ctrl.roll_f0;
            }
        }
        else if (chassis.ctrl.recover_flag == 1)
        {
            chassis.vmc_l->Tp = 0.0f;
            chassis.vmc_l->F0 = 0.0f;
        }
    }
}

void chassis_motor_torque_calc(const uint8_t leg)
{
    if (leg == RIGHT)
    {
        float_constrain(&chassis.vmc_r->F0, -F0_TORCH_LIMIT, F0_TORCH_LIMIT);
        VMC_calc_2(chassis.vmc_r);
        if (chassis.ctrl.jump_flag)
        {
            float_constrain(&chassis.vmc_r->torque_set[0], -JOINT_TORCH_LIMIT_JUMP, JOINT_TORCH_LIMIT_JUMP);
            float_constrain(&chassis.vmc_r->torque_set[1], -JOINT_TORCH_LIMIT_JUMP, JOINT_TORCH_LIMIT_JUMP);
        }
        else
        {
            float_constrain(&chassis.vmc_r->torque_set[0], -JOINT_TORCH_LIMIT_DEFAULT, JOINT_TORCH_LIMIT_DEFAULT);
            float_constrain(&chassis.vmc_r->torque_set[1], -JOINT_TORCH_LIMIT_DEFAULT, JOINT_TORCH_LIMIT_DEFAULT);
        }
    }
    else if (leg == LEFT)
    {
        float_constrain(&chassis.vmc_l->F0, -F0_TORCH_LIMIT, F0_TORCH_LIMIT);
        VMC_calc_2(chassis.vmc_l);
        if (chassis.ctrl.jump_flag2)
        {
            float_constrain(&chassis.vmc_l->torque_set[0], -JOINT_TORCH_LIMIT_JUMP, JOINT_TORCH_LIMIT_JUMP);
            float_constrain(&chassis.vmc_l->torque_set[1], -JOINT_TORCH_LIMIT_JUMP, JOINT_TORCH_LIMIT_JUMP);
        }
        else
        {
            float_constrain(&chassis.vmc_l->torque_set[0], -JOINT_TORCH_LIMIT_DEFAULT, JOINT_TORCH_LIMIT_DEFAULT);
            float_constrain(&chassis.vmc_l->torque_set[1], -JOINT_TORCH_LIMIT_DEFAULT, JOINT_TORCH_LIMIT_DEFAULT);
        }
    }
}

void chassis_motor_control(const uint8_t leg)
{
    if (chassis.ctrl.start_flag)
    {
        if (leg == RIGHT)
        {
            rs02_ctrl_move_private(chassis.joint_motor_right[1], 0.0f, 0.0f, chassis.vmc_r->torque_set[0],0.0f, 0.0f); // 逆时针转为正
            rs02_ctrl_move_private(chassis.joint_motor_right[0], 0.0f, 0.0f,chassis.vmc_r->torque_set[1], 0.0f, 0.0f);
            // rs02_ctrl_move_private(chassis.joint_motor_right[0], 0.0f, 0.0f, 0.0f,0.0f, 0.0f); // 逆时针转为正
            // rs02_ctrl_move_private(chassis.joint_motor_right[1], 0.0f, 0.0f,0.0f, 0.0f, 0.0f);
            //osDelay(CHASSIS_CTRL_LOOP);
            vesc_current_ctrl(chassis.wheel_motor_right, chassis.ctrl.right_T[0] * VESC_TORQUE_COE);
        }
        else if (leg == LEFT)
        {
            rs02_ctrl_move_private(chassis.joint_motor_left[0], 0.0f, 0.0f,chassis.vmc_l->torque_set[0], 0.0f, 0.0f); // 左腿VMC建模与右腿翻转，对应电机不同
            rs02_ctrl_move_private(chassis.joint_motor_left[1], 0.0f, 0.0f,chassis.vmc_l->torque_set[1], 0.0f, 0.0f);
            // rs02_ctrl_move_private(chassis.joint_motor_left[1], 0.0f, 0.0f,0.0f, 0.0f, 0.0f); // 左腿VMC建模与右腿翻转，对应电机不同
            // rs02_ctrl_move_private(chassis.joint_motor_left[0], 0.0f, 0.0f,0.0f, 0.0f, 0.0f);
            //osDelay(CHASSIS_CTRL_LOOP);
            vesc_current_ctrl(chassis.wheel_motor_left, chassis.ctrl.left_T[0] * VESC_TORQUE_COE);
        }
    }
    // if (chassis.ctrl.start_flag)
    // {
    //     if (leg == RIGHT)
    //     {
    //         rs02_ctrl_move_private(chassis.joint_motor_right[0], 0.0f, 0.0f, 0.0f,0.0f, 0.0f); // 逆时针转为正
    //         rs02_ctrl_move_private(chassis.joint_motor_right[1], 0.0f, 0.0f,0.0f, 0.0f, 0.0f);
    //         osDelay(CHASSIS_CTRL_LOOP);
    //         vesc_current_ctrl(chassis.wheel_motor_right, chassis.ctrl.right_T[0] * VESC_TORQUE_COE);
    //     }
    //     else if (leg == LEFT)
    //     {
    //         rs02_ctrl_move_private(chassis.joint_motor_left[1], 0.0f, 0.0f,0.0f, 0.0f, 0.0f); // 左腿VMC建模与右腿翻转，对应电机不同
    //         rs02_ctrl_move_private(chassis.joint_motor_left[0], 0.0f, 0.0f,0.0f, 0.0f, 0.0f);
    //         osDelay(CHASSIS_CTRL_LOOP);
    //         vesc_current_ctrl(chassis.wheel_motor_left, chassis.ctrl.left_T[0] * VESC_TORQUE_COE);
    //     }
    // }
    if (leg == LEFT)
    {
        //const fp32 vofa_send[6] = {chassis.wheel_motor_right->packet.packet_1.erpm, chassis.wheel_motor_left->packet.packet_1.erpm, (fp32)ecr, (fp32)lec_err_cnt, chassis.ctrl.right_T[0], chassis.ctrl.left_T[0]};
        //const fp32 vofa_send[6] = {chassis.joint_motor_right[0]->ecd.pos, chassis.joint_motor_right[1]->ecd.pos, chassis.joint_motor_left[0]->ecd.pos, chassis.joint_motor_left[1]->ecd.pos, chassis.vmc_l->theta, chassis.vmc_l->L0};
        const fp32 vofa_send[6] = {chassis.ctrl.v_filter, chassis.ctrl.x_filter, chassis.ctrl.left_T[0], chassis.ctrl.right_T[0], chassis.ctrl.turn_T, chassis.ctrl.total_yaw};
        // pitch实为roll、右倾为正；roll实为pitch、向下倾为正；yaw左转为正
        // gyro三者分别是roll、pitch、yaw
        vofa_usb_print(vofa_send);
    }
}
