#ifndef STANDARD_ROBOT_C_PS2_H
#define STANDARD_ROBOT_C_PS2_H
#include "typedef.h"

/* ==================== 硬件连接（引脚已在 CubeMX 中配置，见 main.h） ====================
 *  DO  -> PA2  推挽输出，主机发往手柄的数据
 *  DI  <- PA0  上拉输入，手柄发往主机的数据
 *  CS  -> PE9  推挽输出，片选，低有效
 *  CLK -> PE13 推挽输出，时钟，空闲高电平
 * 通信使用 PS2 手柄专用的双向时序，全部由 GPIO 模拟，不占用硬件 SPI。
 */
#define PS2_POLL_PERIOD_US      (10000)     // 读帧节拍 10 ms
/* ==================== 按键定义 ====================
 * key 字段取值：0 表示没有按键按下，1~16 对应下面各个按键；
 * 多个按键同时按下时只报告序号最小的一个（与原 ps2_task.c 的行为一致）。
 */
#define PSB_SELECT      1   /* SELECT */
#define PSB_L3          2   /* 左摇杆按下 */
#define PSB_R3          3   /* 右摇杆按下 */
#define PSB_START       4   /* START */
#define PSB_PAD_UP      5   /* 十字键上 */
#define PSB_PAD_RIGHT   6   /* 十字键右 */
#define PSB_PAD_DOWN    7   /* 十字键下 */
#define PSB_PAD_LEFT    8   /* 十字键左 */
#define PSB_L2          9   /* L2 */
#define PSB_R2          10  /* R2 */
#define PSB_L1          11  /* L1 */
#define PSB_R1          12  /* R1 */
#define PSB_GREEN       13  /* △ */
#define PSB_RED         14  /* ○ */
#define PSB_BLUE        15  /* × */
#define PSB_PINK        16  /* □ */

/* 手柄面板符号与 PSB_* 的对应关系 */
#define PSB_TRIANGLE    PSB_GREEN
#define PSB_CIRCLE      PSB_RED
#define PSB_CROSS       PSB_BLUE
#define PSB_SQUARE      PSB_PINK

#define PS2_KEY_NUM     16  /* 手柄按键总数 */

/* ==================== 原始数据帧 ====================
 * 一帧共 9 字节：frame[1] 为手柄模式字节（0x73 表示模拟红灯模式），
 * frame[3]、frame[4] 为按键位（按下为 0），frame[5]~frame[8] 为右/左摇杆模拟量。
 */
#define PS2_DATA_LEN    9
#define PSS_RX          5   /* 右摇杆 X 轴 */
#define PSS_RY          6   /* 右摇杆 Y 轴 */
#define PSS_LX          7   /* 左摇杆 X 轴 */
#define PSS_LY          8   /* 左摇杆 Y 轴 */

/* ==================== 摇杆参数 ====================
 * 摇杆模拟量范围 0~255，机械中值为 X 轴 127、Y 轴 128；
 * 高于 PS2_STICK_LIMIT_HIGH 或低于 PS2_STICK_LIMIT_LOW 视为摇杆打到极限位置。
 */
#define PS2_STICK_CENTER_X      127
#define PS2_STICK_CENTER_Y      128
#define PS2_STICK_LIMIT_HIGH    192
#define PS2_STICK_LIMIT_LOW     64

/* 摇杆十字限幅开关：置 1 时，若某一轴打到极限位置，则把另一轴钳位到中值，
 * 用于抑制摇杆打满时另一轴的机械串扰漂移（对应原 ps2_task.c 中 PS2_data_read 的处理）。
 * 代价是全向推杆（例如前进与转向同时打满）会被压平，故默认关闭；
 * 需要原始值时可直接读取 instance->frame[PSS_*]。
 */
#ifndef PS2_AXIS_CROSS_LIMIT
#define PS2_AXIS_CROSS_LIMIT    0
#endif

typedef struct
{
    uint8_t key;       // 当前按下的按键，取值为 PSB_*，0 表示无按键
    uint8_t last_key;  // 上一次刷新时的按键值，用于识别按键边沿（按下瞬间）
    uint16_t key_bits; // 16 位原始按键掩码，某位为 0 表示对应按键按下
    uint8_t lx;        // 左摇杆 X 轴模拟量，0~255，中值 127
    uint8_t ly;        // 左摇杆 Y 轴模拟量，0~255，中值 128
    uint8_t rx;        // 右摇杆 X 轴模拟量，0~255，中值 127
    uint8_t ry;        // 右摇杆 Y 轴模拟量，0~255，中值 128
} ps2_data_t;

typedef struct
{
    ps2_data_t ps2_data;         // 解析后的手柄数据，上层直接读取
    uint8_t frame[PS2_DATA_LEN]; // 最近一帧原始数据，用于调试
    uint64_t last_poll_us;       // 上一次读帧的时刻，用于限制读帧节拍
    uint64_t last_config_us;     // 上一次发送配置命令的时刻
    uint8_t mode;                // 最近一帧的模式字节，0x73 为模拟红灯模式
    uint8_t invalid_cnt;         // 连续异常帧计数，用于掉线去抖
    uint8_t valid;               // 1：最近一帧处于模拟红灯模式，数据可信
    uint8_t init;                // 1：已完成初始化（实例已可用，握手结果看 valid）
} ps2_instance;

/* ==================== 接口说明 ====================
 * PS2_Init()    : 上电初始化，需在 DWT_Init() 之后调用一次（设置引脚空闲电平、把手柄配置成模拟红灯模式）。
 *                 手柄未接或未进入模拟模式时不报错，由 Get_PS2_Ptr() 每 200 ms 重试配置。
 * Get_PS2_Ptr() : 取实例指针，内部按 10 ms 节拍刷新一次手柄数据，节拍未到则直接返回上一次的结果。
 *                 单次刷新读一帧耗时约 0.9 ms（GPIO 模拟时序为忙等），且本模块不可重入，
 *                 因此只应在同一个任务上下文中周期调用（建议 10 ms 及更长的周期）。
 *                 未调用 PS2_Init() 时返回 NULL。
 *
 * 线程安全：ps2_data 是逐字段更新的，不是原子快照。直接读结构体（ps2->ps2_data.*）也必须在
 *           与 Get_PS2_Ptr() 相同的任务上下文里进行，且 PS2_Init() 不可与它们并发调用。
 *
 * 数据有效性：valid == 0 时，ps2_data 保留的是上一次有效帧的数值（初值为摇杆中值、无按键），
 *             上层应据此保持上一次的控制量，而不要把 valid == 0 当成“手柄回中”。
 *
 * 上层用法：
 *     ps2_instance *ps2 = Get_PS2_Ptr();
 *     if (ps2 != NULL && ps2->valid)
 *     {
 *         if (ps2->ps2_data.key == PSB_START && ps2->ps2_data.last_key != PSB_START)
 *         {
 *             // START 按下瞬间
 *         }
 *         // 摇杆量的符号与增益由上层根据实际控制需求决定
 *         chassis.ctrl.v_set = (fp32)(ps2->ps2_data.ry - PS2_STICK_CENTER_Y) * RC_V_COE;
 *     }
 */
void PS2_Init(void);
ps2_instance *Get_PS2_Ptr(void);
void PS2_Update(void);

#endif //STANDARD_ROBOT_C_PS2_H
