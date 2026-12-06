/* ============================================================================
 *  Module/USB_VCP  —  USB VCP（虚拟串口）上位机通信模块，实现
 * ----------------------------------------------------------------------------
 *  数据流
 *      上位机 --USB OUT--> OTG_HS 中断 --> CDC_Receive_HS() --> USB_VCP_RxCallback()
 *              --> 拼包（rx_buf）/ CRC 校验 / 解析 --> usb_vcp_instance.cmd
 *      APP 层 --usb_vcp_get_cmd()--> 拷一份快照到 chassis 的命令结构体
 *      APP 层 --usb_vcp_send_state()--> 组帧到 tx_buf --> CDC_Transmit_HS()
 *
 *  为什么解析放在中断里
 *      CDC 的 OUT 包是"来一个包回调一次"，一帧 40 字节的 CMD 又会被拆成 1 个
 *      64 字节以内的 USB 包（本工程 HS + 64 字节 MPS，恰好一包），但协议并不
 *      保证；这里用 256 字节的线性缓冲拼包，只在拼满一帧时做一次 memcpy，
 *      中断里没有动态内存、没有阻塞、没有 FreeRTOS API，和 NUC 模块的
 *      "回调里直接解析到结构体" 的做法一致。
 *
 *  并发
 *      writer：USB 中断（唯一）
 *      reader：chassis 控制任务（唯一）
 *      用 seq_lock 奇偶锁保护 cmd：写入前置奇、写完后置偶；读者发现奇数或者
 *      读的过程中 lock 变了就放弃本次快照（下一拍再取，100 Hz 下丢一帧无所谓）。
 *      控制帧 40 字节、1 kHz 读一次，临界区极短。
 * ========================================================================= */

#include "usb_vcp.h"

#include "main.h"                  /* HAL_GetTick / HAL 句柄 */
#include "crc.h"                   /* Verify_CRC8_Check_Sum / Append_CRC16_Check_Sum */
#include "App/usbd_cdc_if.h"       /* CDC_Transmit_HS / CDC_Is_TxReady */

extern USBD_HandleTypeDef hUsbDeviceHS;

/* 全工程唯一的实例：放静态区，与 vofa_usb 的写法一致（不放 .dma_buffer，
 * 因为 USB 的收发在 usbd_cdc_if.c 自己的 UserRx/TxBufferHS 里完成，
 * 本模块只是协议层，不参与 DMA）。 */
static usb_vcp_instance_t usb_vcp_instance;

/* ------------------------------------------------------------------ 内部函数 */
static void usb_vcp_rx_consume(usb_vcp_instance_t *p, uint16_t n)
{
    if (n >= p->rx_len)
    {
        p->rx_len = 0;
        return;
    }
    memmove(p->rx_buf, p->rx_buf + n, (size_t)(p->rx_len - n));
    p->rx_len = (uint16_t)(p->rx_len - n);
}

/* 把一条合法的控制帧写进实例结构体（USB 中断上下文） */
static void usb_vcp_store_cmd(usb_vcp_instance_t *p, const uint8_t *payload)
{
    p->seq_lock++;               /* 奇数：正在写 */
    __DMB();
    memcpy(&p->cmd, payload, sizeof(usb_vcp_cmd_t));
    p->cmd_seq = p->cmd.seq;
    p->last_cmd_tick = HAL_GetTick();
    __DMB();
    p->seq_lock++;               /* 偶数：写完成 */
    p->rx_frames++;
}

/* 解析 rx_buf 里所有完整的帧（USB 中断上下文） */
static void usb_vcp_rx_parse(usb_vcp_instance_t *p)
{
    while (p->rx_len >= USB_VCP_FRAME_HEADER_LEN)
    {
        /* 1. 对齐到帧头：不是 0xA5 的字节全部丢掉 */
        uint16_t off = 0;
        while (off < p->rx_len && p->rx_buf[off] != USB_VCP_SOF)
            off++;
        if (off > 0)
            usb_vcp_rx_consume(p, off);
        if (p->rx_len < USB_VCP_FRAME_HEADER_LEN)
            return;

        /* 2. 长度检查：只有 CMD 帧（40 字节）是本模块认的帧，
         *    长度对不上说明当前这个 0xA5 是数据里的巧合，丢 1 字节重新同步 */
        const uint16_t data_len = (uint16_t)p->rx_buf[1] | ((uint16_t)p->rx_buf[2] << 8);
        if (data_len != sizeof(usb_vcp_cmd_t))
        {
            p->len_errors++;
            usb_vcp_rx_consume(p, 1);
            continue;
        }
        const uint16_t frame_len = (uint16_t)(USB_VCP_FRAME_HEADER_LEN + data_len + USB_VCP_FRAME_TAIL_LEN);
        if (frame_len > USB_VCP_RX_BUF_SIZE)
        {
            p->len_errors++;
            usb_vcp_rx_consume(p, 1);
            continue;
        }

        /* 3. 还没收齐这一帧（ACK 分包），等下一个 OUT 包 */
        if (p->rx_len < frame_len)
            return;

        /* 4. 校验：先帧头 CRC8，再整帧 CRC16 */
        if (!Verify_CRC8_Check_Sum(p->rx_buf, 5))
        {
            p->crc_errors++;
            usb_vcp_rx_consume(p, 1);
            continue;
        }
        if (!Verify_CRC16_Check_Sum(p->rx_buf, frame_len))
        {
            p->crc_errors++;
            usb_vcp_rx_consume(p, 1);
            continue;
        }

        /* 5. 按 cmd_id 分发。目前只有 CMD 一帧，其它 id 丢弃但整帧消费掉，
         *    这样将来加新帧不会打乱同步 */
        const uint16_t cmd_id = (uint16_t)p->rx_buf[5] | ((uint16_t)p->rx_buf[6] << 8);
        if (cmd_id == USB_VCP_CMD_ID_CTRL)
            usb_vcp_store_cmd(p, &p->rx_buf[USB_VCP_FRAME_HEADER_LEN]);

        usb_vcp_rx_consume(p, frame_len);
    }
}

/* ------------------------------------------------------------------- 对外接口 */
void usb_vcp_init(void)
{
    memset(&usb_vcp_instance, 0, sizeof(usb_vcp_instance));
    /* 0xFFFFFFFF 作为“还没交出去过”的哨兵：上位机第一帧的 seq 可能正好是 0，
     * 若不清成哨兵，usb_vcp_get_cmd() 会把第一帧误判成“不是新帧”。 */
    usb_vcp_instance.last_delivered_seq = 0xFFFFFFFFU;
    usb_vcp_instance.init = 1;
}

usb_vcp_instance_t *Get_USB_VCP_Ptr(void)
{
    return &usb_vcp_instance;
}

void USB_VCP_RxCallback(uint8_t *data, uint32_t len)
{
    usb_vcp_instance_t *p = &usb_vcp_instance;

    if (p->init == 0 || data == NULL || len == 0)
        return;

    p->rx_bytes += len;

    /* 缓冲塞不下时丢最旧的字节（帧是连续的，丢旧留新总能重新同步上） */
    if (len >= USB_VCP_RX_BUF_SIZE)
    {
        data += (len - USB_VCP_RX_BUF_SIZE);
        len = USB_VCP_RX_BUF_SIZE;
        p->rx_len = 0;
    }
    else if ((uint32_t)p->rx_len + len > USB_VCP_RX_BUF_SIZE)
    {
        p->rx_len = 0;
    }

    memcpy(&p->rx_buf[p->rx_len], data, (size_t)len);
    p->rx_len = (uint16_t)(p->rx_len + len);

    usb_vcp_rx_parse(p);
}

uint8_t usb_vcp_get_cmd(usb_vcp_cmd_t *out)
{
    usb_vcp_instance_t *p = &usb_vcp_instance;

    if (out == NULL || p->init == 0)
        return 0;

    const uint32_t lock_before = p->seq_lock;
    if ((lock_before & 1U) != 0U)          /* 中断正在写，下一拍再取 */
        return 0;

    memcpy(out, (const void *)&p->cmd, sizeof(usb_vcp_cmd_t));
    __DMB();
    if (p->seq_lock != lock_before)        /* 读的过程中被中断改过，作废 */
        return 0;

    if (p->rx_frames == 0U)
        return 0;

    if (out->seq == p->last_delivered_seq)
        return 0;

    p->last_delivered_seq = out->seq;
    return 1;
}

uint8_t usb_vcp_send_state(const usb_vcp_state_t *state)
{
    usb_vcp_instance_t *p = &usb_vcp_instance;

    if (p->init == 0 || state == NULL)
        return 0;

    /* 上一帧还没传完就丢弃本帧：宁可少一帧状态，也不能覆盖正在发送的缓冲 */
    if (!CDC_Is_TxReady())
    {
        p->tx_drops++;
        return 0;
    }

    usb_vcp_state_t payload;
    memcpy(&payload, state, sizeof(usb_vcp_state_t));
    payload.tick_ms = HAL_GetTick();
    payload.seq = p->tx_frames + 1U;

    uint8_t *buf = p->tx_buf;
    const uint16_t data_len = (uint16_t)sizeof(usb_vcp_state_t);
    const uint16_t frame_len = (uint16_t)(USB_VCP_FRAME_HEADER_LEN + data_len + USB_VCP_FRAME_TAIL_LEN);

    if (frame_len > USB_VCP_TX_BUF_SIZE)
        return 0;

    buf[0] = USB_VCP_SOF;
    buf[1] = (uint8_t)(data_len & 0xFFU);
    buf[2] = (uint8_t)((data_len >> 8) & 0xFFU);
    buf[3] = (uint8_t)(payload.seq & 0xFFU);
    buf[4] = 0U; /* 待填 CRC8 */
    buf[5] = (uint8_t)((uint16_t)USB_VCP_CMD_ID_STATE & 0xFFU);
    buf[6] = (uint8_t)(((uint16_t)USB_VCP_CMD_ID_STATE >> 8) & 0xFFU);
    memcpy(&buf[USB_VCP_FRAME_HEADER_LEN], &payload, sizeof(usb_vcp_state_t));

    Append_CRC8_Check_Sum(buf, 5);       /* 写 buf[4]：对 buf[0..3] 求 CRC8 */
    Append_CRC16_Check_Sum(buf, frame_len); /* 写最后 2 字节：对 buf[0..frame_len-3] 求 CRC16 */

    if (CDC_Transmit_HS(buf, frame_len) != USBD_OK)
    {
        p->tx_drops++;
        return 0;
    }

    p->tx_frames++;
    return 1;
}

uint8_t usb_vcp_is_ready(void)
{
    return (hUsbDeviceHS.dev_state == USBD_STATE_CONFIGURED) ? 1U : 0U;
}

uint32_t usb_vcp_last_cmd_ms(void)
{
    return usb_vcp_instance.last_cmd_tick;
}
