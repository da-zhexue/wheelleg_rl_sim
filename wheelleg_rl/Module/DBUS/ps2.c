/**
 ******************************************************************************
 * @file    ps2.c
 * @brief   PS2 手柄驱动，使用 GPIO 模拟时序读取手柄的按键与摇杆数据
 * @note    通讯时序参考 PS2 手柄的双向半双工协议：
 *              主机拉低 CS -> 发送 0x01（开始）-> 发送 0x42（请求数据）
 *              -> 读取 7 个字节 -> 拉高 CS
 *          其中 0x42 的应答字节即为手柄当前模式（0x73 为模拟红灯模式）。
 ******************************************************************************
 */
#include "ps2.h"
#include "main.h"
#include "dwt/bsp_dwt.h"

/* ==================== 位时序参数 ==================== */
/* 用整数 DWT_Delay_us 而非 DWT_Delay(秒)：整数比较、无浮点在循环内重算，抖动更小 */
#define PS2_CLK_HALF_PERIOD_US  (5)         // 时钟高、低电平各保持 5 us
#define PS2_BYTE_GAP_US         (16)        // 字节之间以及片选前后的间隔 16 us

/* ==================== 帧间时间参数 ==================== */
#define PS2_RECONFIG_PERIOD_US  (200000)    // 掉线后重新配置的最小间隔 200 ms
#define PS2_OFFLINE_DEBOUNCE    (3)         // 连续多少帧模式异常才判定掉线（约 30 ms）
#define PS2_POWER_ON_DELAY_MS   (50)        // 手柄上电稳定时间
#define PS2_WAKEUP_POLL_NUM     (3)         // 配置前唤醒手柄的短轮询次数
#define PS2_INIT_RETRY          (3)         // 初始化握手的重试次数
#define PS2_INIT_RETRY_DELAY_MS (10)        // 握手失败后的等待时间

/* ==================== 协议命令字 ==================== */
#define PS2_CMD_START           (0x01U)     // 开始通信
#define PS2_CMD_REQUEST         (0x42U)     // 请求数据
#define PS2_CMD_NONE            (0x00U)     // 填充字节
#define PS2_MODE_ANALOG_RED     (0x73U)     // 模拟红灯模式，只有该模式才返回摇杆数据

/* ==================== 引脚操作 ==================== */
#define PS2_CS_HIGH()  HAL_GPIO_WritePin(CS_GPIO_Port, CS_Pin, GPIO_PIN_SET)
#define PS2_CS_LOW()   HAL_GPIO_WritePin(CS_GPIO_Port, CS_Pin, GPIO_PIN_RESET)
#define PS2_CLK_HIGH() HAL_GPIO_WritePin(CLK_GPIO_Port, CLK_Pin, GPIO_PIN_SET)
#define PS2_CLK_LOW()  HAL_GPIO_WritePin(CLK_GPIO_Port, CLK_Pin, GPIO_PIN_RESET)
#define PS2_DO_HIGH()  HAL_GPIO_WritePin(DO_GPIO_Port, DO_Pin, GPIO_PIN_SET)
#define PS2_DO_LOW()   HAL_GPIO_WritePin(DO_GPIO_Port, DO_Pin, GPIO_PIN_RESET)
#define PS2_DI_READ()  (HAL_GPIO_ReadPin(DI_GPIO_Port, DI_Pin) == GPIO_PIN_SET)

/* ==================== 配置命令 ==================== */
/* 短轮询：唤醒手柄 */
static const uint8_t ps2_cfg_poll[] = {0x01, 0x42, 0x00, 0x00, 0x00};
/* 进入配置模式 */
static const uint8_t ps2_cfg_enter[] = {0x01, 0x43, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00};
/* 设置为模拟模式：0x01 为模拟模式、0x00 为数字模式；0x03 表示锁存，按 MODE 键无法再切换 */
static const uint8_t ps2_cfg_analog[] = {0x01, 0x44, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00};
/* 完成并保存配置 */
static const uint8_t ps2_cfg_exit[] = {0x01, 0x43, 0x00, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A};

static ps2_instance ps2_ins;

static void PS2_TransferByte(uint8_t tx_byte, uint8_t *rx_byte);
static void PS2_ReadFrame(uint8_t frame[PS2_DATA_LEN]);
static void PS2_SendCommand(const uint8_t *cmd, uint8_t len);
static void PS2_EnterAnalogMode(void);
static uint8_t PS2_DecodeKey(const uint8_t frame[PS2_DATA_LEN], uint16_t *key_bits);
static void PS2_ParseData(void);

/**
 * @brief  在时钟节拍下收发一个字节，同时完成发送与接收
 * @param  tx_byte 待发送的字节
 * @param  rx_byte 接收到的字节，不需要接收时传 NULL
 * @note   时序由 DWT 忙等产生，若读帧期间被中断打断，位周期会被拉长（只会变慢，不会变快）。
 *         PS2 手柄允许较慢的时钟，因此这里不做临界区保护；读一帧约 0.9 ms 的耗时也已
 *         通过 10 ms 读帧节拍摊薄。
 */
static void PS2_TransferByte(const uint8_t tx_byte, uint8_t *rx_byte)
{
    uint8_t rx = 0;

    for (uint8_t bit = 0x01; bit != 0; bit <<= 1)
    {
        if ((tx_byte & bit) != 0)
            PS2_DO_HIGH();
        else
            PS2_DO_LOW();

        /* 时钟高、低各保持半个周期，时钟高电平期间读取 DI */
        PS2_CLK_HIGH();
        DWT_Delay_us(PS2_CLK_HALF_PERIOD_US);
        PS2_CLK_LOW();
        DWT_Delay_us(PS2_CLK_HALF_PERIOD_US);
        PS2_CLK_HIGH();

        if (PS2_DI_READ())
            rx |= bit;
    }

    /* 字节之间必须留出间隔，否则手柄来不及准备下一个字节 */
    DWT_Delay_us(PS2_BYTE_GAP_US);

    if (rx_byte != NULL)
        *rx_byte = rx;
}

/**
 * @brief  读取一帧完整的手柄数据
 * @param  frame 长度为 PS2_DATA_LEN 的原始数据缓冲区
 */
static void PS2_ReadFrame(uint8_t frame[PS2_DATA_LEN])
{
    memset(frame, 0, PS2_DATA_LEN);

    PS2_CS_LOW();
    PS2_TransferByte(PS2_CMD_START, &frame[0]);   // 开始通信，应答字节不使用
    PS2_TransferByte(PS2_CMD_REQUEST, &frame[1]); // 请求数据，应答字节为手柄模式
    for (uint8_t i = 2; i < PS2_DATA_LEN; i++)    // 依次接收按键与摇杆数据
        PS2_TransferByte(PS2_CMD_NONE, &frame[i]);
    PS2_CS_HIGH();

    DWT_Delay_us(PS2_BYTE_GAP_US);
}

/**
 * @brief  片选有效期间连续发送若干字节（配置命令只发不收）
 * @param  cmd 命令缓冲区
 * @param  len 命令长度
 */
static void PS2_SendCommand(const uint8_t *cmd, const uint8_t len)
{
    if (cmd == NULL || len == 0)
        return;

    PS2_CS_LOW();
    DWT_Delay_us(PS2_BYTE_GAP_US);

    for (uint8_t i = 0; i < len; i++)
        PS2_TransferByte(cmd[i], NULL);

    PS2_CS_HIGH();
    DWT_Delay_us(PS2_BYTE_GAP_US);
}

/**
 * @brief  把手柄配置成模拟红灯模式，并记录本次配置时刻
 */
static void PS2_EnterAnalogMode(void)
{
    for (uint8_t i = 0; i < PS2_WAKEUP_POLL_NUM; i++)
        PS2_SendCommand(ps2_cfg_poll, (uint8_t)__COUNT(ps2_cfg_poll));
    PS2_SendCommand(ps2_cfg_enter, (uint8_t)__COUNT(ps2_cfg_enter));   // 进入配置模式
    PS2_SendCommand(ps2_cfg_analog, (uint8_t)__COUNT(ps2_cfg_analog)); // 选择模拟模式并锁存
    PS2_SendCommand(ps2_cfg_exit, (uint8_t)__COUNT(ps2_cfg_exit));     // 完成并保存配置

    ps2_ins.last_config_us = DWT_GetTimeline_us();
}

/**
 * @brief  解析按键值
 * @param  frame 原始数据帧
 * @param  key_bits 输出 16 位按键掩码，可为 NULL；某位为 0 表示对应按键按下
 * @return 按下的按键序号（PSB_*），0 表示没有按键按下
 */
static uint8_t PS2_DecodeKey(const uint8_t frame[PS2_DATA_LEN], uint16_t *key_bits)
{
    const uint16_t bits = (uint16_t)(((uint16_t)frame[4] << 8) | (uint16_t)frame[3]);

    if (key_bits != NULL)
        *key_bits = bits;

    for (uint8_t i = 0; i < PS2_KEY_NUM; i++)
    {
        if ((bits & (uint16_t)(1u << i)) == 0)
            return (uint8_t)(i + 1);
    }

    return 0;
}

/**
 * @brief  把最近一帧原始数据解析到 ps2_data 中（调用前需确认模式为模拟红灯模式）
 */
static void PS2_ParseData(void)
{
    ps2_data_t *ps2_data = &ps2_ins.ps2_data;
    const uint8_t *frame = ps2_ins.frame;
    const uint8_t rx_raw = frame[PSS_RX];
    const uint8_t ry_raw = frame[PSS_RY];
    uint8_t rx = rx_raw;
    uint8_t ry = ry_raw;

    ps2_data->last_key = ps2_data->key;
    ps2_data->key = PS2_DecodeKey(frame, &ps2_data->key_bits);

#if PS2_AXIS_CROSS_LIMIT
    /* 十字限幅：某一轴打到极限位置时，把另一轴钳位到中值，抑制机械串扰造成的漂移 */
    if (rx_raw > PS2_STICK_LIMIT_HIGH || rx_raw < PS2_STICK_LIMIT_LOW)
        ry = PS2_STICK_CENTER_Y;
    if (ry_raw > PS2_STICK_LIMIT_HIGH || ry_raw < PS2_STICK_LIMIT_LOW)
        rx = PS2_STICK_CENTER_X;
#endif

    ps2_data->rx = rx;
    ps2_data->ry = ry;
    ps2_data->lx = frame[PSS_LX];
    ps2_data->ly = frame[PSS_LY];
}

/**
 * @brief  读一帧并更新数据，手柄不在模拟红灯模式下时尝试重新配置
 * @note   单帧模式字节异常可能只是偶发误码（PS2 协议没有校验和），连续
 *         PS2_OFFLINE_DEBOUNCE 帧异常才判定掉线，避免上层看到一次 10 ms 的虚假失效。
 */
void PS2_Update(void)
{
    PS2_ReadFrame(ps2_ins.frame);
    ps2_ins.mode = ps2_ins.frame[1];
    ps2_ins.last_poll_us = DWT_GetTimeline_us();

    /* 只有模拟红灯模式才返回摇杆数据，其他模式（数字模式、未连接等）视为异常帧 */
    if (ps2_ins.mode != PS2_MODE_ANALOG_RED)
    {
        if (ps2_ins.invalid_cnt < UINT8_MAX)
            ps2_ins.invalid_cnt++;

        if (ps2_ins.invalid_cnt >= PS2_OFFLINE_DEBOUNCE)
        {
            ps2_ins.valid = 0;
            /* 重新配置约需 4 ms，只在确认掉线时发生，且两次配置之间至少间隔 200 ms */
            if (ps2_ins.last_poll_us - ps2_ins.last_config_us >= PS2_RECONFIG_PERIOD_US)
                PS2_EnterAnalogMode();
        }
        return;
    }

    ps2_ins.invalid_cnt = 0;
    ps2_ins.valid = 1;
    PS2_ParseData();
}

/**
 * @brief  手柄初始化：设置引脚空闲电平，把手柄配置成模拟红灯模式
 * @note   依赖 DWT 的微秒延时，必须在 DWT_Init() 之后调用
 */
void PS2_Init(void)
{
    memset(&ps2_ins, 0, sizeof(ps2_ins));

    /* 上电瞬间还没有读到摇杆数据，先按中值处理，避免上层把 0 当成摇杆打满 */
    ps2_ins.ps2_data.lx = PS2_STICK_CENTER_X;
    ps2_ins.ps2_data.ly = PS2_STICK_CENTER_Y;
    ps2_ins.ps2_data.rx = PS2_STICK_CENTER_X;
    ps2_ins.ps2_data.ry = PS2_STICK_CENTER_Y;
    ps2_ins.ps2_data.key_bits = 0xFFFF; // 无按键按下：掩码全 1

    /* 引脚空闲电平：片选拉高、时钟拉高；引脚模式已在 MX_GPIO_Init 中配置 */
    PS2_CS_HIGH();
    PS2_CLK_HIGH();
    PS2_DO_HIGH();

    DWT_Delay_ms(PS2_POWER_ON_DELAY_MS);

    /* init 表示“实例已可用”（引脚已配置、内存已清零），因此必须在握手之前置位：
     * 手柄未上电或未进入模拟模式时，仍要由 Get_PS2_Ptr() 返回实例并周期性重试配置，
     * 否则上电顺序不确定时永远等不到手柄。握手/在线状态由 valid 表示。 */
    ps2_ins.init = 1;
    ps2_ins.last_config_us = DWT_GetTimeline_us();
    ps2_ins.last_poll_us = ps2_ins.last_config_us;

    /* 配置成功后立即读一帧确认握手；失败也不报错，交给 Get_PS2_Ptr 周期性重试 */
    for (uint8_t retry = 0; retry < PS2_INIT_RETRY; retry++)
    {
        PS2_EnterAnalogMode();
        PS2_ReadFrame(ps2_ins.frame);
        ps2_ins.mode = ps2_ins.frame[1];
        ps2_ins.last_poll_us = DWT_GetTimeline_us();

        if (ps2_ins.mode == PS2_MODE_ANALOG_RED)
        {
            ps2_ins.invalid_cnt = 0;
            ps2_ins.valid = 1;
            PS2_ParseData();
            ps2_ins.ps2_data.last_key = ps2_ins.ps2_data.key; // 首次解析不产生按键边沿
            break;
        }

        DWT_Delay_ms(PS2_INIT_RETRY_DELAY_MS);
    }
}

/**
 * @brief  获取手柄实例指针，内部按 10 ms 节拍刷新数据
 * @return 实例指针，未初始化时返回 NULL
 */
ps2_instance *Get_PS2_Ptr(void)
{
    if (ps2_ins.init == 0)
        return NULL;

    /* 节拍未到直接返回上一次的结果，避免在高频调用时反复占用约 0.9 ms 的读帧时间 */
    if (DWT_GetTimeline_us() - ps2_ins.last_poll_us >= PS2_POLL_PERIOD_US)
        PS2_Update();

    return &ps2_ins;
}
