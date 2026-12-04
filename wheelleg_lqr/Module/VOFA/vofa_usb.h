#ifndef DAMIAO_VOFA_USB_H
#define DAMIAO_VOFA_USB_H

#include "App/usbd_cdc_if.h"
#include "typedef.h"
#define VOFA_RX_NUM_MAX 10
#define PARAM_HEADER 0xA5

typedef struct
{
    uint16_t tx_num;
    uint16_t rx_num;
    fp32 rxdata[VOFA_RX_NUM_MAX];
    uint32_t rx_cnt;
    uint8_t ready;
    uint8_t init;
} vofa_usb_t;

void vofa_usb_init(uint16_t txnum, uint16_t rxnum);
void vofa_usb_print(const fp32* data);
vofa_usb_t *Get_VOFA_USB_Ptr(void);

#endif //DAMIAO_VOFA_USB_H