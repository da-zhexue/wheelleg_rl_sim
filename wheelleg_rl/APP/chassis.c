#include "chassis.h"
#include "Power_Ctrl/switch_power.h"
#include "user_lib.h"
#include "observe_task.h"
#include "dwt/bsp_dwt.h"

/* 手柄按键映射：圈（○）启动、叉（×）停止。
 * RL 模式下摇杆不参与控制（速度/转向由上位机策略给出），手柄只当总开关，
 * 这样即使 USB 链路断了，人也能立刻把电机停掉。 */
#define RC_KEY_START PSB_RED   /* 圈：按一次置 start_flag */
#define RC_KEY_STOP PSB_BLUE   /* 叉：按一次清 start_flag */

static chassis_t chassis;

static void chassis_feedback_update(void);
static void chassis_rc_update(void);
static void chassis_cmd_update(void);
static void chassis_control(void);
static uint8_t chassis_cmd_fresh(void);
static uint8_t chassis_armed(void);
static void chassis_hip_output(uint8_t i, fp32 tau_ppo);
static void chassis_wheel_output(fp32 tau_1, fp32 tau_2);
static void chassis_zero_torque(void);

/* RS02 私有协议的速度反馈是 [0, 65535] 映射到 ±RS02_SPEED_MAX（rad/s），
 * 与 rs02_ctrl_move_private() 下发速度用的是同一套编码（见 rs02.c），
 * 这里做逆变换。注意它给的是电机轴角速度，乘 HIP_Q_DIR 之后才是 PPO 的 dq_hip。 */
static fp32 rs02_vel(const rs02_instance *rs02)
{
    return (fp32)rs02->ecd.speed / RS02_UINT16_MAX * 2.0f * RS02_SPEED_MAX - RS02_SPEED_MAX;
}

void chassis_init(void)
{
    chassis.vmc_l = Get_VMC_Leg(LEFT);
    chassis.vmc_r = Get_VMC_Leg(RIGHT);

    chassis.ps2 = Get_PS2_Ptr();
    chassis.ins = Get_INS_Ptr();

    /* 轮子按 PPO 序放：[0] = wheel_joint_1 = 右轮 0x19，[1] = wheel_joint_2 = 左轮 0x1A */
    chassis.wheel[CHASSIS_WHEEL_1] = Get_Vesc_Ptr(0x19); // 右轮
    chassis.wheel[CHASSIS_WHEEL_2] = Get_Vesc_Ptr(0x1A); // 左轮

    /* 髋关节按 PPO 序放（[hip_1, hip_2, hip_4, hip_3]，表见 chassis.h）。
     * 电机 ID 和 CAN 分配都是 module_init.c 里原来那四个，一个没改：
     * 只是 PPO 序把右腿（0x03/0x01）排在 0/1、左腿（0x02/0x04）排在 2/3。 */
    chassis.hip[CHASSIS_HIP_1] = Get_RS02_Ptr(0x03); // 原 joint_motor_right[1]
    chassis.hip[CHASSIS_HIP_2] = Get_RS02_Ptr(0x01); // 原 joint_motor_right[0]
    chassis.hip[CHASSIS_HIP_4] = Get_RS02_Ptr(0x02); // 原 joint_motor_left[0]
    chassis.hip[CHASSIS_HIP_3] = Get_RS02_Ptr(0x04); // 原 joint_motor_left[1]

    chassis.vcp = Get_USB_VCP_Ptr();

    /* 结构体放在 BSS 里本应已清零，但 vofa_usb.c 里踩过“结构体落在未清零区域”的坑，
     * 状态和快照都显式清一次，保证上电默认是“未标定 / 未启动 / 零力矩”。 */
    memset(&chassis.state, 0, sizeof(chassis_state_t));
    memset(&chassis.cmd, 0, sizeof(usb_vcp_cmd_t));

    /* VMC 仍要初始化：observe_task 的速度估计依赖 VMC_calc_1() 算出的
     * L0 / theta / d_theta / d_alpha，和 LQR 版保持一致。 */
    VMC_init(chassis.vmc_l, LEG_LEN_1, LEG_LEN_2, LEG_LEN_5);
    VMC_init(chassis.vmc_r, LEG_LEN_1, LEG_LEN_2, LEG_LEN_5);

    chassis.kp_hip = HIP_KP_DEFAULT;
    chassis.kd_hip = HIP_KD_DEFAULT;

    chassis.init = 1;
}

chassis_t *Get_Chassis_Ptr(void)
{
    return &chassis;
}

void chassis_calibrate_zero(void)
{
    /* 把当前四个髋关节的 ecd.pos 记成 PPO 零位：
     * q_hip[i] = HIP_Q_DIR[i] * (ecd.pos[i] - hip_zero[i])。
     * 标定姿态必须是策略训练时动作 0 对应的站姿，否则策略的
     * “动作 0 = 该姿态”这条映射从一开始就是错的。
     *
     * 运行中拒绝标定：零位会随着车身姿态漂，而且 PD 目标会在一帧内跳变，
     * 相当于给关节一个冲击。要重新标定就先按 × 停机（或让上位机 enable=0）。 */
    if (chassis_armed())
        return;

    for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
        chassis.hip_zero[i] = chassis.hip[i]->ecd.pos;

    chassis.calibrated = 1;
    chassis.start_flag = 0; /* 标定后必须重新启动（○ 或上位机 enable），避免旧的使能状态马上出力 */
}

/* ============================== 1 kHz 控制环 ============================== */
void chassis_task(void *argument)
{
    chassis_init();
    while (1)
    {
        chassis_feedback_update(); // 6 个电机 + IMU + VMC（给 observe_task 用）
        chassis_rc_update();       // 手柄总开关、电源与电机使能时序
        chassis_cmd_update();      // 取上位机控制帧快照、处理标定请求
        chassis_control();         // 髋 PD + 轮力矩 -> 6 个电机
        osDelay(CHASSIS_CTRL_LOOP);
    }
}

static void chassis_feedback_update(void)
{
    /* ---- 4 个髋关节（PPO 序）---- */
    for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
    {
        /* ecd.pos 已是 rad（rs02.c 里做过 ±4π 连续化），减去零位再乘方向表 */
        chassis.state.q_hip[i] = HIP_Q_DIR[i] * (chassis.hip[i]->ecd.pos - chassis.hip_zero[i]);
        chassis.state.dq_hip[i] = HIP_Q_DIR[i] * rs02_vel(chassis.hip[i]);
    }

    /* ---- 2 个轮子：erpm -> 轮端 rad/s（PPO 序，推导见 chassis.h 的 WHEEL_DIR）---- */
    for (uint8_t i = 0; i < CHASSIS_WHEEL_NUM; i++)
    {
        chassis.state.dq_wheel[i] = WHEEL_DIR[i] * (fp32)chassis.wheel[i]->packet.packet_1.erpm
                                    / VESC_SPEED_COE * WHEEL_DPS2RAD;
    }

    /* ---- IMU：符号换算见 chassis.h 的 IMU_PITCH_SIGN 说明。
     * 回传给上位机的位姿按 PPO/仿真约定：pitch 抬头为正、roll 右倾为正、
     * yaw_rate 左转为正，所以 pitch 及其角速度相对 ins.Roll / Gyro[1] 取负。 ---- */
    chassis.state.pitch = -IMU_PITCH_SIGN * chassis.ins->ins.Roll;
    chassis.state.pitch_rate = -IMU_PITCH_SIGN * chassis.ins->ins.Gyro[1];
    chassis.state.roll = chassis.ins->ins.Pitch;
    chassis.state.roll_rate = chassis.ins->ins.Gyro[0];
    chassis.state.yaw_rate = chassis.ins->ins.Gyro[2];

    /* 机体系加速度原样上传，不做符号换算：轴序是否就是 [前, 侧, 上]
     * 需要在真机上核对（见 chassis.h 的 chassis_state_t.acc_b 注释）。 */
    for (uint8_t i = 0; i < 3; i++)
        chassis.state.acc_b[i] = chassis.ins->ins.MotionAccel_b[i];

    /* ---- VMC：只为 observe_task 的估速服务，数值与 LQR 版逐位一致 ----
     * 物理右腿（vmc_r）用 0x01 作 phi4、0x03 作 phi1，俯仰取 IMU_PITCH_SIGN*Roll；
     * 物理左腿（vmc_l）用 0x02 作 phi1、0x04 作 phi4，俯仰取反
     * （左右腿 VMC 建模是翻转关系，见 LQR 版 chassis_task.c 的注释）。
     * 这里用的是物理左右腿，与上面的 PPO 序号是两个维度。 */
    const fp32 pitch_r = IMU_PITCH_SIGN * chassis.ins->ins.Roll;
    const fp32 pitchgyro_r = IMU_PITCH_SIGN * chassis.ins->ins.Gyro[1];
    chassis.vmc_r->phi4 = chassis.hip[CHASSIS_HIP_2]->ecd.pos + PI / 2.0f;
    chassis.vmc_r->phi1 = chassis.hip[CHASSIS_HIP_1]->ecd.pos + PI / 2.0f;
    VMC_calc_1(chassis.vmc_r, pitch_r, pitchgyro_r, CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000.0f);

    chassis.vmc_l->phi1 = chassis.hip[CHASSIS_HIP_4]->ecd.pos + PI / 2.0f;
    chassis.vmc_l->phi4 = chassis.hip[CHASSIS_HIP_3]->ecd.pos + PI / 2.0f;
    VMC_calc_1(chassis.vmc_l, -pitch_r, -pitchgyro_r, CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000.0f);

    /* ---- 离地检测（BSP/algorithm/vmc.c:85 的 ground_detection）----
     * 每周期调一次，结果进 chassis.state，由 chassis_upload_task() 写进 status 的
     * bit7（物理左腿）/ bit8（物理右腿），上位机拿它当观测的第 40/41 维。
     * 加速度用竖直方向（惯性系 z）运动加速度 ins.MotionAccel_n[2]，与 LQR 版
     * wheelleg_lqr/APP/chassis_task.c:415 的写法一致；这个量在 ins.c 里已经
     * 扣掉重力（Accel - gravity_b），静止时约 0，公式要的就是它。
     * 注意：本固件没有 VMC 力控环（不调用 VMC_calc_2()），所以 vmc->F0 / Tp 恒为 0，
     * ground_detection() 里的 FN 只剩 0.6×加速度项——阈值 3 N 的语义与 LQR 版不同，
     * 需要上车实测标定后才能信这个标志。
     * 更稳的做法：用本周期实际下发的髋力矩 tau_hip[0..3]、经 VMC 雅可比
     * （VMC_calc_2() 的 j11/j12/j21/j22，2×2 求逆）反投影出 F0/Tp，再代回
     * ground_detection() 算 FN——那才是“支持力 < 3 N”的原始语义。
     * ground_detection() 内部有 static 滑动平均（每腿 4 点），所以只在 1 kHz 环里
     * 调一次、别在别处重复调用。 */
    const fp32 acc_z = chassis.ins->ins.MotionAccel_n[2];
    chassis.state.airborne_left = ground_detection(chassis.vmc_l, acc_z);
    chassis.state.airborne_right = ground_detection(chassis.vmc_r, acc_z);

    /* 机体系速度：前进方向由 observe_task 的卡尔曼滤波给出，侧向没有传感器 */
    chassis.state.v_fwd = Get_Observe_Velocity();
    chassis.state.v_lat = 0.0f;

    chassis.state.tick = HAL_GetTick();
}

static void chassis_rc_update(void)
{
    /* 手柄读一帧约 0.9 ms，所以只在 10 ms 节拍上真正读总线，
     * 其余周期沿用上一次的结果（与 LQR 版 chassis_task.c 的
     * chassis_rc_update 一致）。
     * PS2 模块不可重入：本函数只在 1 kHz 控制任务里调用。 */
    if (DWT_GetTimeline_us() - chassis.ps2->last_poll_us >= PS2_POLL_PERIOD_US)
        PS2_Update();

    /* 按键边沿检测：只有“刚按下”的那一拍 key_new 非 0，
     * 按住不放不会重复触发，相邻两拍相同也只算一次。 */
    static uint8_t last_key = 0;
    const uint8_t key = chassis.ps2->ps2_data.key;
    const uint8_t key_new = (key != last_key) ? key : 0;
    last_key = key;

    /* 圈（○）置位、叉（×）清零：PS2 侧的启动标志。
     * 真正的“总开关”是 chassis_armed()：CHASSIS_ARM_FROM_HOST = 1 时它还会认上位机
     * 的 enable（要求已标定 + 控制帧新鲜），所以只有 Xbox 手柄的台架也能起车；
     * 设成 0 则回到“必须先按 ○”的行为。 */
    if (key_new == RC_KEY_START)
        chassis.start_flag = 1;
    else if (key_new == RC_KEY_STOP)
        chassis.start_flag = 0;

    /* 电源与电机使能时序照抄 LQR 版 chassis_task.c 的 chassis_rc_update：
     * 只在“停止 -> 运行”那一次给电并使能电机，只在“运行 -> 停止”那一次
     * 断电并关电机（带清错误）。RS02 使能要重复发送、每次间隔 10 ms，
     * 否则偶发丢帧的电机就收不到；这一段 osDelay 会让 1 kHz 环停顿
     * 约 1.4 s（启动）/ 0.4 s（停止），期间不出力，属于预期行为。
     * 四个髋关节在 PPO 序里就是 0x03/0x01/0x02/0x04，全都要使能。 */
    static uint8_t poweroff = 1;
    if (chassis_armed())
    {
        if (poweroff)
        {
            Power_OUT1_ON; Power_OUT2_ON;
            osDelay(1000); /* 等电源轨稳定，与 LQR 版一致 */
            for (uint8_t i = 0; i < 10; i++)
            {
                for (uint8_t m = 0; m < CHASSIS_HIP_NUM; m++)
                {
                    rs02_enable_private(chassis.hip[m]);
                    osDelay(10);
                }
            }
        }
        poweroff = 0;
    }
    else
    {
        Power_OUT1_OFF; Power_OUT2_OFF;
        if (!poweroff) /* 只在 运行 -> 停止 的那一次执行 */
        {
            for (uint8_t i = 0; i < 10; i++)
            {
                for (uint8_t m = 0; m < CHASSIS_HIP_NUM; m++)
                {
                    rs02_disable_private(chassis.hip[m], 1);
                    osDelay(10);
                }
            }
        }
        poweroff = 1;
    }
}

static void chassis_cmd_update(void)
{
    /* 中断侧（USB_VCP_RxCallback）写好最新控制帧，任务侧只拷一份快照，
     * 不阻塞、不加锁；seq 在 chassis.cmd 里随快照一起更新。 */
    (void)usb_vcp_get_cmd(&chassis.cmd);
    chassis.cmd_seq = chassis.cmd.seq;
    chassis.cmd_last_ms = usb_vcp_last_cmd_ms();

    /* 标定请求只在 flags 的上升沿处理一次：上位机可能在连续多帧里
     * 保持该位为 1，如果每帧都标定，零位就会一直跟着当前姿态走。 */
    static uint16_t last_flags = 0;
    const uint16_t flags = chassis.cmd.flags;
    if ((flags & USB_VCP_FLAG_CALIBRATE) != 0U && (last_flags & USB_VCP_FLAG_CALIBRATE) == 0U)
        chassis_calibrate_zero();
    last_flags = flags;
}

/* 控制帧是否“新鲜”：最近一次合法控制帧在 CHASSIS_CMD_TIMEOUT_MS 以内。
 * usb_vcp_last_cmd_ms() 在上电后没收到任何帧时返回 0，
 * 先用 != 0 排除“开机前 200 ms 里 0 也算新鲜”的假象。 */
static uint8_t chassis_cmd_fresh(void)
{
    if (chassis.cmd_last_ms == 0U)
        return 0;
    return ((uint32_t)(HAL_GetTick() - chassis.cmd_last_ms) < CHASSIS_CMD_TIMEOUT_MS) ? 1 : 0;
}

/* 总开关是否打开（决定上电/使能时序，以及 chassis_control() 允不允许出力）。
 *
 * CHASSIS_ARM_FROM_HOST = 1（默认）：PS2 ○ 与“上位机 enable”二选一。
 *   后者还要求髋零位已标定、且控制帧新鲜——所以上位机 B 键、拔线、上位机崩溃、
 *   换标定都会立刻掉使能，安全性由这三条兜住，而不是靠那把 PS2 硬件钥匙。
 * CHASSIS_ARM_FROM_HOST = 0：只认 PS2 ○，与 LQR 版一致。
 *
 * 注意本函数在 chassis_rc_update() 里被调用，而 cmd 快照由 chassis_cmd_update()
 * 更新，两者相差一个 1 ms 控制周期；对“要不要上电”这种毫秒级决策没有影响。 */
static uint8_t chassis_armed(void)
{
#if CHASSIS_ARM_FROM_HOST
    if (chassis.start_flag)
        return 1;
    return (uint8_t)(chassis.cmd.enable != 0U && chassis.calibrated != 0U && chassis_cmd_fresh());
#else
    return chassis.start_flag;
#endif
}

/* 下发一个髋关节力矩：先按峰值限幅，再按方向表翻到电机系。
 * RS02 走 MIT 模式、kp = kd = 0，所以电机只执行力矩前馈，
 * PD 完全在 MCU 上算（与仿真 actions.py 的 apply_actions 一致）。 */
static void chassis_hip_output(const uint8_t i, fp32 tau_ppo)
{
    float_constrain(&tau_ppo, -HIP_TORQUE_LIMIT, HIP_TORQUE_LIMIT);
    chassis.state.tau_hip[i] = tau_ppo;
    rs02_ctrl_move_private(chassis.hip[i], 0.0f, 0.0f, HIP_Q_DIR[i] * tau_ppo, 0.0f, 0.0f);
}

/* 下发轮端力矩：限幅后按方向表换算成相电流（vesc_current_ctrl() 内部
 * 再按 ±VESC_CURRENT_MAX 限一次，本函数不重复处理）。
 * tau_1 / tau_2 是 sim 的 joint effort 语义（[0] 右轮、[1] 左轮）。 */
static void chassis_wheel_output(fp32 tau_1, fp32 tau_2)
{
    float_constrain(&tau_1, -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT);
    float_constrain(&tau_2, -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT);

    chassis.state.tau_wheel[CHASSIS_WHEEL_1] = tau_1;
    chassis.state.tau_wheel[CHASSIS_WHEEL_2] = tau_2;

    vesc_current_ctrl(chassis.wheel[CHASSIS_WHEEL_1],
                      WHEEL_DIR[CHASSIS_WHEEL_1] * tau_1 * VESC_TORQUE_COE);
    vesc_current_ctrl(chassis.wheel[CHASSIS_WHEEL_2],
                      WHEEL_DIR[CHASSIS_WHEEL_2] * tau_2 * VESC_TORQUE_COE);
}

/* 零力矩：未启动 / 未标定 / 上位机没使能时都走这里。
 * rs02_init() 里已经使能过电机，必须持续发 0 力矩，
 * 否则停车瞬间会残留上一帧的出力。 */
static void chassis_zero_torque(void)
{
    for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
        chassis_hip_output(i, 0.0f);
    chassis_wheel_output(0.0f, 0.0f);
}

static void chassis_control(void)
{
    /* status 分两半写：控制侧的两个位（ENABLED / CMD_TIMEOUT）由本函数维护，
     * 链路 / 标定 / 手柄位由 chassis_upload_task 组装，避免两个任务写同一个字。 */
    chassis.state.status = 0;

    const uint8_t fresh = chassis_cmd_fresh();

    /* 控制帧里的增益优先（> 0 才生效），0 表示用默认值。
     * 回显给上位机的 kp/kd 必须和真正用的一致，否则上位机调参会看错。 */
    chassis.kp_hip = (chassis.cmd.kp_hip > 0.0f) ? chassis.cmd.kp_hip : HIP_KP_DEFAULT;
    chassis.kd_hip = (chassis.cmd.kd_hip > 0.0f) ? chassis.cmd.kd_hip : HIP_KD_DEFAULT;

    if (!chassis_armed())
    {
        /* 总开关没打开：零力矩，电源/电机使能由 chassis_rc_update 负责关掉 */
        chassis_zero_torque();
        return;
    }

    if (!fresh)
    {
        /* 运行中控制帧超时：髋关节只做阻尼，轮子卸力。
         * 阻尼写在与 PD 相同的 PPO 坐标系里（tau = -kd*dq_ppo），
         * 再按方向表翻到电机系，符号和正常控制保持一致。 */
        for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
            chassis_hip_output(i, -CHASSIS_TIMEOUT_KD * chassis.state.dq_hip[i]);
        chassis_wheel_output(0.0f, 0.0f);
        chassis.state.status |= USB_VCP_STATUS_CMD_TIMEOUT;
        return;
    }

    if (!chassis.calibrated || !chassis.cmd.enable)
    {
        /* 髋关节零位没标定 / 上位机还没使能：保持卸力，等上位机把流程走完
         * （先标定，再 enable）。这里不能“先跑起来再说”，
         * 否则策略的目标角度整体偏移一个未标定的量。 */
        chassis_zero_torque();
        return;
    }

    /* 正常跑策略：髋关节位置 PD（显式阻尼，和 actions.py 的 apply_actions 相同），
     * 轮端直接给策略算出的力矩。 */
    for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
    {
        const fp32 tau = chassis.kp_hip * (chassis.cmd.q_hip[i] - chassis.state.q_hip[i])
                       - chassis.kd_hip * chassis.state.dq_hip[i];
        chassis_hip_output(i, tau);
    }
    chassis_wheel_output(chassis.cmd.tau_wheel[CHASSIS_WHEEL_1],
                         chassis.cmd.tau_wheel[CHASSIS_WHEEL_2]);

    chassis.state.status |= USB_VCP_STATUS_ENABLED;
}

/* ============================== 200 Hz 状态回传 ============================== */
void chassis_upload_task(void *argument)
{
    /* chassis_init() 在控制任务里跑，这里只等标志，不去抢初始化 */
    while (!chassis.init)
        osDelay(CHASSIS_CTRL_LOOP);

    uint32_t seq = 0;
    usb_vcp_state_t st;

    while (1)
    {
        memset(&st, 0, sizeof(usb_vcp_state_t)); /* 结构体是 packed 的 128 字节，先清零最省心 */

        st.tick_ms = HAL_GetTick();
        st.seq = seq++;
        st.cmd_seq = chassis.cmd_seq;

        /* status：控制侧的 ENABLED / CMD_TIMEOUT 已经在 chassis.state.status 里，
         * 这里补链路、标定、总开关三类状态位。 */
        uint16_t status = chassis.state.status;
        if (usb_vcp_is_ready())
            status |= USB_VCP_STATUS_USB_READY;
        if (chassis_cmd_fresh())
            status |= USB_VCP_STATUS_RX_ALIVE;
        if (chassis.calibrated)
            status |= USB_VCP_STATUS_CALIBRATED;
        if (chassis.start_flag)
            status |= USB_VCP_STATUS_PS2_START;
        if (chassis_armed())
            status |= USB_VCP_STATUS_ARMED;
        /* 离地标志：chassis_feedback_update() 在 1 kHz 环里每周期算好，
         * 这里只做一次快照拷贝（bit7 = 物理左腿，bit8 = 物理右腿）。 */
        if (chassis.state.airborne_left)
            status |= USB_VCP_STATUS_LEFT_AIRBORNE;
        if (chassis.state.airborne_right)
            status |= USB_VCP_STATUS_RIGHT_AIRBORNE;
        st.status = status;

        /* error：bit0..3 对应 PPO 序的四个髋关节（ecd.error 非 0 即置位）；
         * bit4..5 是轮子，VESC 的状态帧里只有 erpm/电流/占空比、没有错误码，
         * 所以这两位固定为 0。 */
        for (uint8_t i = 0; i < CHASSIS_HIP_NUM; i++)
            if (chassis.hip[i]->ecd.error != 0U)
                st.error |= (uint16_t)(1U << i);

        /* 反馈 + 实际下发的力矩，整体照搬一致快照 */
        memcpy(st.q_hip, chassis.state.q_hip, sizeof(st.q_hip));
        memcpy(st.dq_hip, chassis.state.dq_hip, sizeof(st.dq_hip));
        memcpy(st.dq_wheel, chassis.state.dq_wheel, sizeof(st.dq_wheel));
        memcpy(st.tau_hip, chassis.state.tau_hip, sizeof(st.tau_hip));
        memcpy(st.tau_wheel, chassis.state.tau_wheel, sizeof(st.tau_wheel));
        memcpy(st.acc_b, chassis.state.acc_b, sizeof(st.acc_b));

        st.pitch = chassis.state.pitch;
        st.roll = chassis.state.roll;
        st.pitch_rate = chassis.state.pitch_rate;
        st.roll_rate = chassis.state.roll_rate;
        st.yaw_rate = chassis.state.yaw_rate;

        st.v_body[0] = chassis.state.v_fwd;
        st.v_body[1] = chassis.state.v_lat;

        /* 增益回显：上位机据此确认 MCU 真正用的是默认值还是帧里带的增益 */
        st.kp_hip = chassis.kp_hip;
        st.kd_hip = chassis.kd_hip;

        /* 发送忙时 usb_vcp_send_state() 直接丢帧并计数，不阻塞：
         * 状态回传丢一帧无所谓，不能让它拖慢 1 kHz 控制环。 */
        (void)usb_vcp_send_state(&st);

        osDelay(CHASSIS_UPLOAD_LOOP_MS);
    }
}
