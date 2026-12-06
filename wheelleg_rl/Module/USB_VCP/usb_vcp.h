#ifndef WHEELLEG_USB_VCP_H
#define WHEELLEG_USB_VCP_H

/* ============================================================================
 *  Module/USB_VCP  —  USB VCP（虚拟串口）上位机通信模块
 * ----------------------------------------------------------------------------
 *  角色      : STM32 作为 USB CDC 设备（USB_DEVICE/App/usbd_cdc_if.c 已配好 HS CDC），
 *              上位机（src/ctrl 的 WheelLegController 类）打开该虚拟串口跑 PPO 策略：
 *              上位机 100 Hz 下发 6 个电机的目标，MCU 1 kHz 闭环执行并 200 Hz 回传状态。
 *  中断读取  : USB OUT 包在 OTG_HS 中断里经 CDC_Receive_HS() 进入
 *              USB_VCP_RxCallback()，在这里拼包、校验、解析，结果直接写进
 *              usb_vcp_instance.cmd 结构体（带序号锁，任务侧 usb_vcp_get_cmd() 取快照）。
 *  写出对齐  : 写法与本目录下 NUC / VOFA / usart 三个模块保持一致——
 *              结构体放静态实例、xxx_init() + Get_XXX_Ptr() 提供指针、
 *              回调函数只做"收字节 -> 解析到结构体"，业务逻辑留给 APP 层。
 *  协议来源  : 帧格式照抄 Module/NUC/nuc.c（RoboMaster 裁判系统帧 + CRC8/CRC16），
 *              CRC 表在 BSP/algorithm/crc.c，上位机侧实现见 src/ctrl/protocol.py。
 *
 *  帧格式（与 nuc.c 完全一致）
 *  ---------------------------------------------------------------------------
 *      [0]        0xA5                      帧头
 *      [1..2]     data_length   u16 小端    payload 长度（不含 7 字节帧头与 2 字节 CRC16）
 *      [3]        seq           u8          发送方自增序号（回环用）
 *      [4]        CRC8                      对 [0..3]，初值 0xFF，表 BSP/algorithm/crc.c
 *      [5..6]     cmd_id        u16 小端
 *      [7..]      data                      payload（从第 7 字节开始）
 *      [7+len..]  CRC16         u16 小端    对 [0..7+len-1]，初值 0xFFFF
 *
 *      一帧总长 = 9 + data_length（7 字节帧头 + payload + 2 字节 CRC16）。
 *      USB 包最多 64 字节，因此一帧会被拆成多个 OUT 包；模块内部的接收缓冲负责
 *      拼包（见 usb_vcp.c 的 usb_vcp_rx_parse）。
 *
 *  cmd_id
 *  ---------------------------------------------------------------------------
 *      0x0301  USB_VCP_CMD_ID_STATE   MCU -> 上位机（usb_vcp_state_t，128 字节）
 *      0x0302  USB_VCP_CMD_ID_CTRL    上位机 -> MCU（usb_vcp_cmd_t，40 字节）
 *
 *  约定
 *  ---------------------------------------------------------------------------
 *  * 关节顺序一律用 PPO 动作序（src/ppo/wheelleg_ppo/tasks/actions.py）：
 *        [0] hip_1 / thigh_joint_1 —— 右腿 A 髋（后髋），rs02 0x03
 *        [1] hip_2 / thigh_joint_2 —— 右腿 E 髋（前髋），rs02 0x01
 *        [2] hip_4 / thigh_joint_4 —— 左腿 A 髋（后髋），rs02 0x02
 *        [3] hip_3 / thigh_joint_3 —— 左腿 E 髋（前髋），rs02 0x04
 *        [4] wheel_1 / wheel_joint_1 —— 右轮，VESC 0x19
 *        [5] wheel_2 / wheel_joint_2 —— 左轮，VESC 0x1A
 *    （注意：仿真 LEGS 命名里的 "L" 是实机右腿，见 urdf/MuJoCo/robot/joint_directions.md；
 *      USB 上一律只出现上面的 sim 关节语义，实机左右映射只在 APP/chassis.c 里做。）
 *  * 所有浮点数为 IEEE754 单精度、小端；结构体 1 字节对齐（__attribute__((packed))）。
 *  * 角度单位为 rad，力矩 N*m，速度 rad/s，加速度 m/s^2。
 *  * q_hip / dq_hip / tau_hip 都是 sim 关节坐标（>0 与仿真同向），
 *    dq_wheel / tau_wheel 是 sim 的 wheel_joint_1/2 关节量与关节力矩：
 *      wheel_joint_1（右轮）：正 = 前进滚动 / 前进力矩；
 *      wheel_joint_2（左轮）：正 = 后退滚动 / 后退力矩（MJCF 里两轮轴互为镜像）。
 *    所以“两个轮都往前滚”= wheel_1 正、wheel_2 负；上位机不要在这里做“前进为正”的归一化。
 *  * 位姿符号沿用仿真约定（src/ppo/wheelleg_ppo/tasks/state.py）：pitch 抬头为正、
 *    roll 向右倾为正、yaw_rate 左转为正。IMU 原始量的符号换算见 APP/chassis.c
 *    的 chassis_feedback_update()。
 * ========================================================================= */

#include "typedef.h"

/* ============================== 协议常量 ============================== */
#define USB_VCP_SOF                 0xA5U   /* 帧头 */
/* 帧头 7 字节：SOF(1) + data_length(2) + seq(1) + CRC8(1) + cmd_id(2)，
 * 所以 payload 从第 7 字节开始；整个帧的额外开销是 7 + 2(CRC16) = 9 字节。 */
#define USB_VCP_FRAME_HEADER_LEN    7U
#define USB_VCP_FRAME_TAIL_LEN      2U      /* CRC16 */
#define USB_VCP_FRAME_OVERHEAD      (USB_VCP_FRAME_HEADER_LEN + USB_VCP_FRAME_TAIL_LEN)
#define USB_VCP_RX_BUF_SIZE         256U    /* 拼包缓冲，>= 4 帧控制帧 */
#define USB_VCP_TX_BUF_SIZE         160U    /* 状态帧 = 9 + 128 = 137 字节 */

typedef enum
{
    USB_VCP_CMD_ID_STATE = 0x0301,          /* MCU -> 上位机：状态帧 */
    USB_VCP_CMD_ID_CTRL  = 0x0302,          /* 上位机 -> MCU：控制帧 */
} usb_vcp_cmd_id_t;

/* status 位域 */
#define USB_VCP_STATUS_USB_READY    (1U << 0)   /* USB 已枚举并配置（可收发） */
#define USB_VCP_STATUS_RX_ALIVE     (1U << 1)   /* 最近 USB_VCP_CMD_TIMEOUT_MS 内收到过控制帧 */
#define USB_VCP_STATUS_ENABLED      (1U << 2)   /* 正在按策略出力（髋 PD + 轮力矩已下发） */
#define USB_VCP_STATUS_CALIBRATED   (1U << 3)   /* 髋关节零位已标定 */
#define USB_VCP_STATUS_CMD_TIMEOUT  (1U << 4)   /* 控制帧超时，已进入阻尼保护 */
#define USB_VCP_STATUS_PS2_START    (1U << 5)   /* PS2 ○/× 的启动标志（不管总开关来源如何都上报） */
#define USB_VCP_STATUS_ARMED        (1U << 6)   /* 总开关已打开：PS2 ○ 或（CHASSIS_ARM_FROM_HOST=1 时）
                                                 * 上位机 enable + 标定完成 + 控制帧新鲜 */
/* 离地标志（status bit7/8）：由 APP/chassis.c 每周期调用 BSP/algorithm/vmc.c 的
 * ground_detection() 得到，语义见 vmc.c 的注释（支持力 < 3 N 判为离地）。
 * 注意是**物理**左右腿：bit7 <- chassis.vmc_l（物理左腿，PPO 髋序 2/3），
 * bit8 <- chassis.vmc_r（物理右腿，PPO 髋序 0/1）。仿真的 "L/R" 标签与实际左右相反，
 * 上位机 src/ctrl 在组装观测时才做这个互换（见 protocol.py 的 STATUS_*_AIRBORNE）。
 * 两位都落在原有的 uint16_t status 里，128 字节的 payload 长度不变：
 * 老固件不发这两位时上位机读到 0 = 未离地。 */
#define USB_VCP_STATUS_LEFT_AIRBORNE  (1U << 7) /* 物理左腿离地（ground_detection(vmc_l)） */
#define USB_VCP_STATUS_RIGHT_AIRBORNE (1U << 8) /* 物理右腿离地（ground_detection(vmc_r)） */

/* 控制帧 flags 位域 */
#define USB_VCP_FLAG_CALIBRATE      (1U << 0)   /* 请求标定：把当前髋角记成 PPO 零位 */

/* ============================== 数据帧 ============================== */
/* MCU -> 上位机，data_length = sizeof(usb_vcp_state_t) = 128 */
typedef struct __attribute__((packed))
{
    uint32_t tick_ms;      /* 上电以来的毫秒数（HAL_GetTick） */
    uint32_t seq;          /* 状态帧自增序号 */
    uint32_t cmd_seq;      /* 最近一次收到的控制帧序号（回环，上位机据此算延迟/丢包） */
    uint16_t status;       /* USB_VCP_STATUS_* 位域 */
    uint16_t error;        /* 电机错误位：bit0..3 = 髋[PPO 序]，bit4..5 = 轮 */

    float q_hip[4];        /* 髋关节角 rad（PPO 关节序，>0 与仿真同向） */
    float dq_hip[4];       /* 髋关节角速度 rad/s */
    float dq_wheel[2];     /* 轮角速度 rad/s，前进滚动为正 */
    float tau_hip[4];      /* 实际下发的髋力矩 N*m（PPO 关节序） */
    float tau_wheel[2];    /* 实际下发的轮端力矩 N*m（前进为正） */

    float pitch;           /* rad，抬头为正 */
    float roll;            /* rad，向右倾为正 */
    float pitch_rate;      /* rad/s */
    float roll_rate;       /* rad/s */
    float yaw_rate;        /* rad/s，左转为正 */

    float acc_b[3];        /* 机体系加速度 m/s^2：[前, 侧, 上]，ins.MotionAccel_b 原值 */
    float v_body[2];       /* 机体系速度估计 m/s：[前, 侧]（observe_task 的卡尔曼滤波） */

    float kp_hip;          /* 当前使用的髋 PD 比例增益（回显） */
    float kd_hip;          /* 当前使用的髋 PD 微分增益（回显） */
} usb_vcp_state_t;

/* 上位机 -> MCU，data_length = sizeof(usb_vcp_cmd_t) = 40 */
typedef struct __attribute__((packed))
{
    uint32_t seq;          /* 上位机自增序号 */
    uint8_t enable;        /* 1 = 使能（跑策略）；0 = 停止（卸力 + 关电机） */
    uint8_t mode;          /* 预留：0 = 位置 + 力矩（当前唯一模式） */
    uint16_t flags;        /* USB_VCP_FLAG_* */

    float q_hip[4];        /* 髋关节位置目标 rad（PPO 关节序） */
    float tau_wheel[2];    /* 轮端力矩目标 N*m，前进为正 */
    float kp_hip;          /* 髋 PD 比例增益；0 = 用 chassis.c 的默认值 */
    float kd_hip;          /* 髋 PD 微分增益；0 = 用 chassis.c 的默认值 */
} usb_vcp_cmd_t;

/* ============================== 实例 ============================== */
typedef struct
{
    usb_vcp_cmd_t cmd;          /* 中断里写入的最新控制帧（seq_lock 保护） */
    volatile uint32_t seq_lock; /* 奇偶锁：写入前置奇、写完后置偶 */
    volatile uint32_t cmd_seq;  /* 已解析到的控制帧序号 */
    volatile uint32_t last_cmd_tick; /* 最近一帧合法控制帧的 HAL_GetTick() */
    uint32_t last_delivered_seq;     /* 上一次 usb_vcp_get_cmd() 交出去的序号 */
    volatile uint32_t rx_frames; /* 累计合法控制帧数 */
    volatile uint32_t rx_bytes;
    volatile uint32_t crc_errors;
    volatile uint32_t len_errors;
    volatile uint32_t tx_frames;
    volatile uint32_t tx_drops;

    uint8_t rx_buf[USB_VCP_RX_BUF_SIZE];
    uint16_t rx_len;
    uint8_t tx_buf[USB_VCP_TX_BUF_SIZE];

    uint8_t init;
} usb_vcp_instance_t;

/* ============================== 接口 ==============================
 * usb_vcp_init()           : 与其它 Module 一样在 Modules_Init() 里调用一次。
 *                            CDC 本身的初始化由 MX_USB_DEVICE_Init() 负责
 *                            （freertos.c 的 defaultTask 里），本函数只清状态。
 * USB_VCP_RxCallback()     : USB 中断上下文调用（usbd_cdc_if.c 的 CDC_Receive_HS），
 *                            只做拼包/校验/解析，不调用任何阻塞 API、不发信号量。
 * usb_vcp_get_cmd()        : 任务上下文调用，拷一份最新的控制帧快照。
 *                            返回 1 表示 out->seq 与上次调用不同（有新帧）。
 * usb_vcp_send_state()     : 任务上下文调用，组 STATE 帧并通过 CDC 发出；
 *                            发送忙（上一帧还没传完）时直接丢弃并计数，不阻塞。
 *                            入参里的 tick_ms / seq 两个字段由模块填写（调用者留 0 即可），
 *                            其余字段由 APP 层填。
 * usb_vcp_is_ready()       : USB 已配置（上位机可以发数据了）返回 1。
 * usb_vcp_last_cmd_ms()    : 最近一次合法控制帧的 HAL_GetTick()，用于超时判断；
 *                            从未收到过返回 0（调用者用 (HAL_GetTick() - t) 判断即可）。
 */
void usb_vcp_init(void);
usb_vcp_instance_t *Get_USB_VCP_Ptr(void);

void USB_VCP_RxCallback(uint8_t *data, uint32_t len);

uint8_t usb_vcp_get_cmd(usb_vcp_cmd_t *out);
uint8_t usb_vcp_send_state(const usb_vcp_state_t *state);
uint8_t usb_vcp_is_ready(void);
uint32_t usb_vcp_last_cmd_ms(void);

#endif /* WHEELLEG_USB_VCP_H */
