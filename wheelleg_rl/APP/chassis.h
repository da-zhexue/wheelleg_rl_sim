#ifndef DAMIAO_CHASSIS_H
#define DAMIAO_CHASSIS_H

#include "typedef.h"
#include "vmc.h"
#include "IMU/INS/ins.h"
#include "motor/RS/rs02.h"
#include "motor/VESC/vesc.h"
#include "DBUS/ps2.h"
#include "USB_VCP/usb_vcp.h"

/* ============================== 职责 ==============================
 * 本文件是“RL 部署固件”的底盘层：上位机（src/ctrl 的 WheelLegController）
 * 以 100 Hz 跑内置 PPO 策略，算出 6 个电机的目标，经 USB VCP 下发；MCU 只做执行，
 * 有两个任务：
 *   chassis_task        : 1 kHz 硬实时环，读 6 个电机 + IMU，跑髋 PD + 轮力矩，
 *                         顺便把 VMC_calc_1() 跑起来供 observe_task 估速。
 *   chassis_upload_task : 200 Hz 状态回传，把 chassis.state 打成 usb_vcp_state_t。
 * 与 LQR 版（wheelleg_lqr 工程的 chassis_task.c）相比，这里没有 LQR、没有腿长 PID、
 * 没有跳跃/离地状态机——平衡与行走全部由策略在 PC 上算，固件不能“帮忙”，
 * 否则策略看到的动力学和仿真不一致，sim2real 直接崩。
 * ================================================================= */

/* ============================== 时序 ==============================
 * 上位机 100 Hz 下发控制帧，MCU 1 kHz 执行、200 Hz 回传。
 * CHASSIS_CMD_TIMEOUT_MS 取 200 ms：允许连丢 20 帧再兜底，一旦超时，
 * 髋关节立即切到阻尼、轮子卸力（见 chassis_control()），
 * 既不会拿“最后一帧”的力矩一直顶着，也不会像硬复位那样直接瘫掉。 */
#define CHASSIS_CTRL_LOOP           1       /* 控制环周期，单位 ms（1 kHz） */
#define CHASSIS_UPLOAD_LOOP_MS      5       /* 状态回传周期，单位 ms（200 Hz） */
#define CHASSIS_CMD_TIMEOUT_MS      200     /* 控制帧超时判据，单位 ms */

/* 控制帧超时后的髋关节阻尼系数，单位 N*m/(rad/s)。
 * 取值很小：超时只是保护而不是控制模式——能止住髋关节的自由摆动，
 * 又不会在失联期间一直顶着腿。 */
#define CHASSIS_TIMEOUT_KD          1.0f

/* ==================== 总开关来源 ====================
 * 0：总开关只认 PS2 手柄（○ 置位 / × 清零），上位机的 enable 必须等总开关打开后才生效。
 *    这是 LQR 版的原始行为，相当于一把硬件钥匙。
 * 1（默认）：总开关 = PS2 ○ **或** 上位机 enable；后者还要求“髋零位已标定”且
 *    “控制帧新鲜（< 200 ms）”。这样只接 Xbox 手柄 + 上位机、没有 PS2 的台架也能起车，
 *    而上位机 B 键停机 / 拔 USB / 上位机崩溃都会立刻掉使能（断电 + 关电机）。
 *    两种来源都上报在 status 里：bit5 = PS2 的 ○ 状态，bit6 = 真正 arm。
 * 想恢复“必须按 PS2 ○ 才能动”的严格模式，把这里改成 0 重新编译（或 -DCHASSIS_ARM_FROM_HOST=0）。 */
#ifndef CHASSIS_ARM_FROM_HOST
#define CHASSIS_ARM_FROM_HOST       1
#endif

/* VMC_calc_1() 的预测延时拍数，沿用 LQR 版 chassis_task.c 的取值：
 * dt = CHASSIS_CTRL_LOOP * CHASSIS_DELAY_CNT / 1000 = 3 ms（CAN 发送 + 电机执行延时）。
 * observe_task.c 的 v_forward 用到了 VMC 的 d_theta/d_L0/d_alpha，
 * 这个值一改，估速的数值就全变了，所以别随手动。 */
#define CHASSIS_DELAY_CNT           3.0f

/* ==================== 电机映射（PPO 关节序） ====================
 * 顺序 = 仿真执行器序（src/ppo/wheelleg_ppo/assets/wheelleg.xml 的
 * [hip_1, hip_2, hip_4, hip_3, wheel_1, wheel_2]），
 * 也是 usb_vcp_state_t / usb_vcp_cmd_t 里所有数组的顺序，三处必须完全一致：
 *
 *   PPO idx | sim 执行器 | 物理侧 | 固件电机   | HIP_Q_DIR | LQR 版对应指针
 *   --------+------------+--------+------------+-----------+------------------
 *      0    | hip_1      | 右腿   | rs02 0x03  |    +1     | joint_motor_right[1]
 *      1    | hip_2      | 右腿   | rs02 0x01  |    +1     | joint_motor_right[0]
 *      2    | hip_4      | 左腿   | rs02 0x02  |    -1     | joint_motor_left[0]
 *      3    | hip_3      | 左腿   | rs02 0x04  |    -1     | joint_motor_left[1]
 *      4    | wheel_1    | 右轮   | VESC 0x19  |    -1     | wheel_motor_right
 *      5    | wheel_2    | 左轮   | VESC 0x1A  |    -1     | wheel_motor_left
 *
 * “物理侧”是按 URDF/MuJoCo 的关节世界轴核对的（urdf/MuJoCo/robot/
 * joint_directions.md：前进 = +Y、上 = +Z ⇒ 右侧 = +X；thigh_link_1/2 与
 * wheel_link_1 都在 +X 侧，故 hip_1/hip_2/wheel_1 是右腿/右轮）。
 * 注意 sim/训练代码（kinematics.py）内部把 thigh 1/2 叫 "L"、thigh 4/3 叫 "R"，
 * 与机器人物理左右相反——本固件一律用上表的“PPO idx + 电机 ID”说话，
 * 日志、注释、上报数据都不要再混用 sim 的 L/R 标签。
 *
 * 电机 ID 与 CAN 总线分配沿用 module_init.c，一个都没动：
 *   0x02/0x04 在 hfdcan1，0x01/0x03 在 hfdcan2，0x1A/0x19 在 hfdcan2。
 * 下发路径和回传路径必须共用这张表，否则左右腿的反馈与指令会错位。 */
enum
{
    CHASSIS_HIP_1 = 0,      /* hip_1 / thigh_joint_1：右腿 A 髋，rs02 0x03 */
    CHASSIS_HIP_2,          /* hip_2 / thigh_joint_2：右腿 E 髋，rs02 0x01 */
    CHASSIS_HIP_4,          /* hip_4 / thigh_joint_4：左腿 A 髋，rs02 0x02 */
    CHASSIS_HIP_3,          /* hip_3 / thigh_joint_3：左腿 E 髋，rs02 0x04 */
    CHASSIS_HIP_NUM,        /* 髋关节数量 = 4 */
};

enum
{
    CHASSIS_WHEEL_1 = 0,    /* wheel_joint_1：右轮，VESC 0x19 */
    CHASSIS_WHEEL_2,        /* wheel_joint_2：左轮，VESC 0x1A */
    CHASSIS_WHEEL_NUM,      /* 轮子数量 = 2 */
};

/* ==================== PD 增益与力矩限幅（与仿真对齐） ====================
 * 数值来源 src/ppo/wheelleg_ppo/tasks/actions.py 与
 * src/ppo/wheelleg_ppo/assets/wheelleg.xml：
 *   hip_kp = 40.0、hip_kd = 0.3。actions.py 对 kd 有明确注释：这里的
 *   阻尼项是显式阻尼，稳定界为 kd < 2*J/dt，17 N*m 的电机上 kd 取 2.0
 *   就会让闭链腿抖起来，剩下的由模型自身的关节阻尼负责。
 * 力矩上限取 MuJoCo 执行器的 ctrlrange（策略在仿真里能被限到的最大值）：
 *   <motor name="hip_1..4" ctrlrange="-17.0 17.0"/>  RS02 峰值 17、额定 6 N*m
 *   <motor name="wheel_1,2" ctrlrange="-3.0 3.0"/>   轮毂电机峰值 3、额定 1 N*m
 * 固件与仿真用同一个包络，sim2real 时才不会出现“仿真能出力、真机被限掉”的偏差。
 * 轮端 3 N*m 折电流 = 3 * VESC_TORQUE_COE = 15 A，仍在 VESC_CURRENT_MAX(50 A) 内。
 * 上位机的控制帧里带 kp_hip / kd_hip（0 表示用下面的默认值），
 * 方便在真机上只调参、不重刷固件。
 *
 * 注意：src/ctrl 的 WheelLegController 默认显式下发训练增益 120 / 0.4
 * （src/ppo/wheelleg_ppo/tasks/env_cfg.py 的 HIP_KP / HIP_KD），下面的
 * 40 / 0.3 只是“帧里传 0”时的兜底（例如旧版上位机、或手工发帧调试）。 */
#define HIP_KP_DEFAULT              40.0f
#define HIP_KD_DEFAULT              0.3f
#define HIP_TORQUE_LIMIT            17.0f
#define WHEEL_TORQUE_LIMIT          3.0f

/* ==================== 髋关节方向表 ====================
 * 统一换算式（本文件所有髋关节数组都按上面的 PPO 关节序）：
 *
 *     q_hip[i]     = HIP_Q_DIR[i] * (ecd_pos[i] - hip_zero[i])
 *     dq_hip[i]    = HIP_Q_DIR[i] * ecd_speed_to_rads(...)
 *     tau_motor[i] = HIP_Q_DIR[i] * tau_ppo[i]
 *
 * 也就是“反馈乘一次、力矩乘一次”，这样 PD 律
 * tau_ppo = kp*(q_target - q_ppo) - kd*dq_ppo 在 PPO 坐标系里天然成立，
 * 不需要在别处再补符号。hip_zero[i] 由上位机发 USB_VCP_FLAG_CALIBRATE
 * 触发的 chassis_calibrate_zero() 记录（标定姿态必须是策略训练时
 * 动作 0 对应的那个站姿）。
 *
 * 符号推导（三条已知事实推一个符号）：
 *   a) urdf/MuJoCo/robot/joint_directions.md（mjData.xaxis 实测）：约定前进 = +Y、
 *      上 = +Z，于是右侧 = +X；thigh_joint_1/2 的世界轴是 -X、thigh_joint_3/4 是 +X。
 *   b) 固件 VMC 的机体系是 x 前、y 下（vmc.c：alpha = PI/2 - phi0，向前为正），
 *      仿真机体系是 x 前、y 上 ⇒ 同一根连杆的角满足 phi_sim = -phi_fw。
 *   c) kinematics.py：phi1 = phiA0 + sA*q、phi4 = phiE0 + sE*q；
 *      thigh 1/2 那侧 sA = sE = -1，thigh 4/3 那侧 sA = sE = +1。
 * 把 b)+c) 代入固件的 phi 赋值（phi = ecd.pos + PI/2，见 chassis.c 的
 * chassis_feedback_update）可得：thigh 1/2 的两个关节角随 ecd.pos 增大（+1），
 * thigh 4/3 的两个随 ecd.pos 减小（-1），即 {+1, +1, -1, -1}。
 *
 * 【必须上车核对，约一分钟】
 *   离地、用小 kp（例如 5）或直接手推：把 PPO 0 号关节（rs02 0x03）往车头
 *   方向掰，chassis.state.q_hip[0] 必须增大；不增大就把 HIP_Q_DIR[0] 取反。
 *   1 号（0x01）、2 号（0x02）、3 号（0x04）逐个同样核对。
 *   四项没核对完不要上电跑策略。
 */
static const fp32 HIP_Q_DIR[4] = {+1.0f, +1.0f, -1.0f, -1.0f};

/* ==================== 轮子方向 ====================
 * 推导链（两步，很容易搞反，写清楚）：
 *   1) 仿真侧关节轴（joint_directions.md，用 mjData.xaxis 实测）：
 *      wheel_joint_1（右轮，在 +X 侧）世界轴 -X，正力矩 ⇒ 轮子向前滚（+Y）；
 *      wheel_joint_2（左轮，在 -X 侧）世界轴 +X，正力矩 ⇒ 轮子向后滚（-Y）。
 *   2) 固件侧速度观测（observe_task.c）：两轮的速度项都写成
 *      -(fp32)erpm / VESC_SPEED_COE * WHEEL_DPS2RAD，而前进速度取的是
 *      aver_v = (vrb - vlb)/2（两轮相减），因此要求“前进”时两轮 erpm 反号：
 *      erpm(0x1A 左) > 0、erpm(0x19 右) < 0（两个 VESC 是镜像接线）。
 * 由 1) + 2) 得到（下标 = PPO 序，[0] 右轮 0x19、[1] 左轮 0x1A）：
 *
 *     dq_wheel[i]  = WHEEL_DIR[i] * erpm / VESC_SPEED_COE * WHEEL_DPS2RAD
 *     电流指令      = WHEEL_DIR[i] * tau_wheel[i] * VESC_TORQUE_COE
 *
 * 两个轮子的系数都是 -1（速度与力矩同一个 -1）：右轮前进时 erpm < 0、
 * 左轮前进时 erpm > 0，而 sim 关节正方向对右轮是前进、对左轮是后退，
 * 所以两个通道都要反一次号。
 * VESC_SPEED_COE = 极对数/6、VESC_TORQUE_COE = 5.0、WHEEL_DPS2RAD = pi/180，
 * 分别定义在 vesc.h / observe_task.h；两轮都是直驱（GEAR_RATIO = 1）。
 *
 * 注意 tau_wheel[] 用的是 sim 的 joint effort 语义（= 策略原始动作 × wheel_scale），
 * 不是“两轮都前进为正”：wheel_joint_1 正 = 前进，wheel_joint_2 正 = 后退。
 * 这是策略在仿真里学到的符号，固件不要替它“归一化”。
 *
 * 【上车核对】离地：用手把右轮往前滚，dq_wheel[0] 必须为正；左轮往前滚，
 * dq_wheel[1] 必须为正。再下发 tau_wheel[0]=+0.2（右轮应向前转）、
 * tau_wheel[1]=+0.2（左轮应向后转，这就是 sim 语义）。
 * 哪一项反了就把 WHEEL_DIR 的对应项取反。 */
static const fp32 WHEEL_DIR[2] = {-1.0f, -1.0f};

/* ==================== 四杆腿几何（m） ====================
 * 与 vmc.h 的注释 / 仿真 robot.xml 一致：
 * 大腿 0.0725、小腿 0.1400、同一腿两髋关节 A/E 前后间距 0.0790。
 * 仅用于 VMC_init()，observe_task 的估速要用它算出的 L0/theta/d_alpha。 */
#define LEG_LEN_1                   0.0725f   /* 大腿（髋 -> 膝） */
#define LEG_LEN_2                   0.1400f   /* 小腿（膝 -> 轮心） */
#define LEG_LEN_5                   0.0790f   /* 两髋关节 A/E 间距 */

/* ==================== IMU 符号 ====================
 * IMU 装车后的实际含义（沿用 LQR 版 chassis_task.c 末尾的实测注释：
 * “pitch实为roll、右倾为正；roll实为pitch、向下倾为正；yaw左转为正”）：
 *   ins.Roll  实为 pitch，且“低头为正”；
 *   ins.Pitch 实为 roll，且“右倾为正”；
 *   ins.Yaw   左转为正；
 *   ins.Gyro[0]/[1]/[2] 分别是 roll / pitch / yaw 角速度。
 *
 * 两处用法：
 *   1) VMC_calc_1() 的输入 pitchR =  IMU_PITCH_SIGN * ins.Roll（保持 LQR 版原样，
 *      observe_task 的估速依赖这套数值，不能改）；
 *   2) 回传给上位机的位姿按 PPO/仿真约定（pitch 抬头为正、roll 右倾为正、
 *      yaw_rate 左转为正），所以 pitch = -IMU_PITCH_SIGN * ins.Roll。
 * 上车发现俯仰方向反了，只改这一个宏，两处同时纠正。 */
#define IMU_PITCH_SIGN              (1.0f)

/* ============================== 反馈 + 输出快照 ==============================
 * 一个控制周期结束后的“一致快照”：200 Hz 回传任务直接拷它，不再碰电机，
 * 避免把两个任务之间的半更新状态（比如四个髋角只有两个是新的）发上去。
 * 所有数组都按 PPO 关节序，单位 rad、rad/s、N*m。 */
typedef struct
{
    fp32 q_hip[4];          /* 髋关节角 rad（PPO 序，>0 与仿真同向） */
    fp32 dq_hip[4];         /* 髋关节角速度 rad/s */
    fp32 dq_wheel[2];       /* 轮角速度 rad/s（sim 关节语义：[0] 右轮正=前进，[1] 左轮正=后退） */
    fp32 tau_hip[4];        /* 本周期实际下发的髋力矩 N*m（PPO 序） */
    fp32 tau_wheel[2];      /* 本周期实际下发的轮端力矩 N*m（sim joint effort 语义） */

    fp32 pitch;             /* rad，抬头为正 */
    fp32 roll;              /* rad，向右倾为正 */
    fp32 pitch_rate;        /* rad/s */
    fp32 roll_rate;         /* rad/s */
    fp32 yaw_rate;          /* rad/s，左转为正 */

    fp32 acc_b[3];          /* 机体系加速度 m/s^2：ins.MotionAccel_b 原值（[前, 侧, 上] 的轴序未在真机核实） */
    fp32 v_fwd;             /* 机体系前进速度 m/s，observe_task 的卡尔曼滤波输出 */
    fp32 v_lat;             /* 机体系侧向速度 m/s，目前没有传感器，恒为 0 */

    /* 离地检测：ground_detection() 的结果（1 = 离地），每周期在
     * chassis_feedback_update() 里算，chassis_upload_task() 写进 status 的
     * USB_VCP_STATUS_LEFT_AIRBORNE / _RIGHT_AIRBORNE 位。
     * left 是**物理左腿**（vmc_l），right 是物理右腿（vmc_r）；仿真标签正好相反。 */
    uint8_t airborne_left;
    uint8_t airborne_right;

    uint16_t status;        /* 控制侧的 USB_VCP_STATUS_* 位（ENABLED / CMD_TIMEOUT） */
    uint16_t error;         /* bit0..3 = 四个髋关节的 ecd.error（PPO 序），bit4..5 = 轮（预留） */
    uint32_t tick;          /* 本周期读取时刻，HAL_GetTick()，单位 ms */
} chassis_state_t;

/* ============================== 底盘实例 ============================== */
typedef struct
{
    usb_vcp_cmd_t cmd;      /* 最近一帧控制帧的快照（中断写、任务读） */
    uint32_t cmd_seq;       /* 快照里的序号，回传给上位机做回环统计 */
    uint32_t cmd_last_ms;   /* 最近一帧的 HAL_GetTick()，0 表示上电后还没收到过 */

    fp32 hip_zero[4];       /* 髋关节零位（ecd.pos 原始系），标定后写入 */
    fp32 kp_hip;            /* 当前实际使用的髋 PD 增益（回显给上位机） */
    fp32 kd_hip;

    vmc_leg_t *vmc_l;       /* 左腿 VMC，仅用于给 observe_task 提供 L0/theta（物理左腿） */
    vmc_leg_t *vmc_r;       /* 右腿 VMC（物理右腿） */
    INS_t *ins;
    ps2_instance *ps2;      /* PS2 手柄：○ 启动 / × 停止（总开关的来源之一，见 CHASSIS_ARM_FROM_HOST） */
    vesc_instance_t *wheel[2]; /* 轮子电机指针，PPO 序：[0] = 0x19 右轮，[1] = 0x1A 左轮 */
    rs02_instance *hip[4];  /* 髋关节电机指针，PPO 序（见文件头的映射表） */
    usb_vcp_instance_t *vcp;

    chassis_state_t state;  /* 一致的反馈 + 输出快照 */

    uint8_t calibrated;     /* 1 = 髋关节零位已标定（未标定不允许出力） */
    uint8_t start_flag;     /* PS2 手柄的启动标志（○ 置位 / × 清零） */
    uint8_t init;           /* chassis_init() 完成标志 */
} chassis_t;

/* 初始化：取各模块实例指针、清状态、VMC_init。
 * 由 chassis_task 在任务上下文里调用一次；它依赖 Modules_Init() 已经把
 * 电机 / INS / PS2 / USB_VCP 的实例都准备好。 */
void chassis_init(void);

/* 1 kHz 控制任务：反馈 -> 手柄 -> 控制帧 -> 6 个电机 */
void chassis_task(void *argument);

/* 200 Hz 状态回传任务：组 usb_vcp_state_t 并发送，忙则丢帧不阻塞 */
void chassis_upload_task(void *argument);

/* 取底盘实例指针（调试用；正常路径不用） */
chassis_t *Get_Chassis_Ptr(void);

/* 把当前四个髋关节的 ecd.pos 记成 PPO 零位。停机状态下才生效，
 * 上位机通过控制帧的 USB_VCP_FLAG_CALIBRATE 位请求。 */
void chassis_calibrate_zero(void);

#endif //DAMIAO_CHASSIS_H
