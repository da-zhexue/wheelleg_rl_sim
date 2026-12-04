// FUCK 灵足
#include "rs02.h"

static rs02_instance rs02_ins[RS02_NUM_INSTANCES];
static uint8_t motorid_index[RS02_NUM_INSTANCES];

void get_rs02_measure_mit(const uint8_t* rx_data, uint32_t id, void* arg);
void get_rs02_measure_private(const uint8_t* rx_data, uint32_t id, void* arg);
RS02_Status_t rs02_init(FDCAN_HandleTypeDef *hcan, const uint8_t motorid, const uint8_t masterid, const uint8_t mode, const uint8_t protocol)
{
    rs02_instance *rs02 = NULL;
    for (uint8_t i = 0; i < 5; i++)
    {
        if (motorid == motorid_index[i])
            return RS02_ALREADY_INITIALIZED;
        if (motorid_index[i] == 0)
        {
            rs02 = &rs02_ins[i];
            motorid_index[i] = motorid;
            break;
        }
    }
    if (rs02 == NULL)
        return RS02_ERROR;

    rs02->can_ins = BSP_CAN_Init(hcan);
    rs02->motorid = motorid;
    rs02->masterid = masterid;
    rs02->protocol = protocol;

    if (protocol == RS02_PROTOCOL_PRIVATE)
    {
        // 主机id默认是0xFD
        // 私有协议用扩展can，所有控制指令都通过写入参数实现，除了运控模式一个控制指令需要发两个can，不知道这sb电机的通信协议是怎么设计的
        rs02_set_ctrlmode_private(rs02, mode); // 依旧先设置模式再使能
        osDelay(1);
        BSP_CAN_RegisterExtCallback(rs02->can_ins, ((RS02_CMD_CALLBACK << 24) | (motorid << 8) | masterid), 0x1F00FFFF, get_rs02_measure_private, &rs02->ecd);
        rs02_enable_private(rs02);
        osDelay(1);
    }
    return RS02_OK;
}

void rs02_enable_private(const rs02_instance* rs02)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    const uint32_t txid = ((RS02_CMD_ENABLE << 24) | (rs02->masterid << 8) | rs02->motorid);
    const uint8_t tx_data[8] = {0};
    BSP_CAN_Transmit(rs02->can_ins, txid, FDCAN_EXTENDED_ID, tx_data, 8);
}

void rs02_disable_private(const rs02_instance* rs02, const uint8_t clear_error)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    const uint32_t txid = ((RS02_CMD_DISABLE << 24) | (rs02->masterid << 8) | rs02->motorid);
    uint8_t tx_data[8] = {0};
    if (clear_error) tx_data[0] = 0x01;
    BSP_CAN_Transmit(rs02->can_ins, txid, FDCAN_EXTENDED_ID, tx_data, 8);
}

void rs02_setzero_private(const rs02_instance* rs02)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;
    rs02_disable_private(rs02, 1);
    osDelay(1);
    const uint32_t txid = ((RS02_CMD_SETZERO << 24) | (rs02->masterid << 8) | rs02->motorid);
    const uint8_t tx_data[8] = {0};
    BSP_CAN_Transmit(rs02->can_ins, txid, FDCAN_EXTENDED_ID, tx_data, 8);
    // osDelay(1);
    // rs02_enable_private(rs02_ins);
}

void rs02_setparam_private(const rs02_instance* rs02, const uint16_t param_id, const fp32 param_value, const uint8_t param_mode)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    const uint32_t txid = ((RS02_CMD_SETPARAM << 24) | (rs02->masterid << 8) | rs02->motorid);
    uint8_t tx_data[8] = {0};
    memcpy(tx_data, &param_id, 2);
    if (param_mode == Set_parameter) {
        memcpy(&tx_data[4], &param_value, 4);
    } else if (param_mode == Set_mode) {
        tx_data[4] = (uint8_t)param_value;
        tx_data[5] = 0x00;
        tx_data[6] = 0x00;
        tx_data[7] = 0x00;
    }
    BSP_CAN_Transmit(rs02->can_ins, txid, FDCAN_EXTENDED_ID, tx_data, 8);
}

void rs02_set_ctrlmode_private(const rs02_instance* rs02, const uint8_t mode)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    rs02_setparam_private(rs02, 0x7005, mode, Set_mode);
}

void rs02_ctrl_pos_private(const rs02_instance* rs02, const fp32 angle, const fp32 speed)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    rs02_setparam_private(rs02, 0x7017, speed, Set_parameter);
    rs02_setparam_private(rs02, 0x7016, angle, Set_parameter);
}

void rs02_ctrl_move_private(const rs02_instance* rs02, const fp32 angle, const fp32 speed, const fp32 torque, const fp32 kp, const fp32 kd)
{
    if (rs02 == NULL)
        return;
    if (rs02->protocol != RS02_PROTOCOL_PRIVATE)
        return;

    const uint16_t angle_uint16 = (uint16_t)((angle + RS02_ECD_MAX) * RS02_UINT16_MAX / (2 * RS02_ECD_MAX));
    const uint16_t speed_uint16 = (uint16_t)((speed + RS02_SPEED_MAX) * RS02_UINT16_MAX / (2 * RS02_SPEED_MAX));
    const uint16_t torque_uint16 = (uint16_t)((torque + RS02_TORCH_MAX) * RS02_UINT16_MAX / (2 * RS02_TORCH_MAX));
    const uint16_t kp_uint16 = (int16_t)(kp * RS02_UINT16_MAX / RS02_KP_MAX);
    const uint16_t kd_uint16 = (int16_t)(kd * RS02_UINT16_MAX / RS02_KD_MAX);
    const uint32_t txid = ((RS02_CMD_MOVECTRL << 24) | (torque_uint16 << 8) | rs02->motorid);
    uint8_t tx_data[8] = {0};
    memcpy(tx_data, &angle_uint16, 2);
    memcpy(tx_data + 2, &speed_uint16, 2);
    memcpy(tx_data + 4, &kp_uint16, 2);
    memcpy(tx_data + 6, &kd_uint16, 2);
    BSP_CAN_Transmit(rs02->can_ins, txid, FDCAN_EXTENDED_ID, tx_data, 8);
}

void get_rs02_measure_private(const uint8_t* rx_data, uint32_t id, void* arg)
{
    if(rx_data == NULL || arg == NULL)
        return;

    rs02_ecd_t *ecd = (rs02_ecd_t*)arg;
    ecd->error = (id >> 16) & 0x3F;
    ecd->ecd = (rx_data[0] << 8) | rx_data[1];
    ecd->speed = (rx_data[2] << 8) | rx_data[3];
    ecd->torque = (rx_data[4] << 8) | rx_data[5];
    ecd->temperature = (rx_data[6] << 8) | rx_data[7];
    if (ecd->ecd_offset == 0)
    {
        ecd->ecd_offset = ecd->ecd;
        ecd->pos = (fp32)ecd->ecd / RS02_UINT16_MAX * 2.0f * RS02_ECD_MAX - RS02_ECD_MAX;
        if (ecd->pos >= PI && ecd->pos < 3 * PI) ecd->pos_fix = 2 * PI;
        if (ecd->pos >= 3 * PI) ecd->pos_fix = 4 * PI;
        if (ecd->pos <= -PI && ecd->pos > -3 * PI) ecd->pos_fix = -2 * PI;
        if (ecd->pos <= -3 * PI) ecd->pos_fix = -4 * PI;
        if (ecd->pos > -PI && ecd->pos < PI) ecd->pos_fix = 0;
    }
    ecd->pos = (fp32)ecd->ecd / RS02_UINT16_MAX * 2.0f * RS02_ECD_MAX - RS02_ECD_MAX - ecd->pos_fix;
}

rs02_instance* Get_RS02_Ptr(const uint8_t motorid)
{
    for (uint8_t i = 0; i < RS02_NUM_INSTANCES; i++)
        if (motorid == motorid_index[i])
            return &rs02_ins[i];
    return NULL;
}
