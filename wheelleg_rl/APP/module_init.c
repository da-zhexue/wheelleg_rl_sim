#include "module_init.h"

#include "fdcan.h"
#include "usart.h"
#include "dwt/bsp_dwt.h"
#include "DBUS/ps2.h"
#include "IMU/INS/ins.h"
#include "motor/RS/rs02.h"
#include "motor/VESC/vesc.h"
#include "LED/ws2812.h"
#include "VOFA/vofa.h"
#include "VOFA/vofa_usb.h"
#include "USB_VCP/usb_vcp.h"

void Modules_Init(void) {
    DWT_Init(DWT_CLOCK_FREQ);

    PS2_Init();
    BMI088_Init();
    INS_Init();

    rs02_init(&hfdcan1, 0x02, 0xFD, RS02_MODE_MIT, RS02_PROTOCOL_PRIVATE); // 左前
    rs02_init(&hfdcan1, 0x04, 0xFD, RS02_MODE_MIT, RS02_PROTOCOL_PRIVATE); // 左后
    rs02_init(&hfdcan2, 0x01, 0xFD, RS02_MODE_MIT, RS02_PROTOCOL_PRIVATE); // 右前
    rs02_init(&hfdcan2, 0x03, 0xFD, RS02_MODE_MIT, RS02_PROTOCOL_PRIVATE); // 右后

    vesc_init(0x1A, &hfdcan2); // 左轮
    vesc_init(0x19, &hfdcan2); // 右轮

    WS2812_SPI_Init(1);
    //vofa_init(&huart1, 6, 0);
    //vofa_usb_init(6, 0); // 这条 CDC 链路现在归上位机的 USB_VCP 协议，VOFA 不再占用
    usb_vcp_init();

#ifdef CHASSIS
#endif
}
