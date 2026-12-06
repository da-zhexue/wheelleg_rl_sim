#ifndef DAMIAO_OBSERVE_TASK_H
#define DAMIAO_OBSERVE_TASK_H
#include "typedef.h"
#include "kalman_filter.h"
#include "motor/VESC/vesc.h"
#include "IMU/INS/ins.h"
#include "vmc.h"

/* 轮半径：真机 CAD 57 mm 轮径 => 0.02848 m（仿真 controller.py 的 R 同值） */
#define WHEEL_RADIUS 0.02848f
#define WHEEL_REDUCTION_RATIO 19.0f // 仅 INFANTRY(M3508) 使用；英雄直驱的传动比见 VESC_GEAR_RATIO
#define WHEEL_RPM2RAD (3.1415926f / (60.0f * WHEEL_REDUCTION_RATIO))
#define WHEEL_DPS2RAD (3.1415926f / 180.0f)
#define OBESERVE_TASK_LOOP 1


typedef struct
{
    KalmanFilter_t kf;
    fp32 fliter_output[2];
    vmc_leg_t *leg_left;
    vmc_leg_t *leg_right;

    vesc_instance_t *wheel_motor_left;
    vesc_instance_t *wheel_motor_right;

    INS_t *ins;

    fp32 wheel_rad;
} Observe_t;

void Observe_Task(void *argument);
fp32 Get_Observe_Velocity(void);
fp32 Get_Observe_Position_Delta(void);

#endif //DAMIAO_OBSERVE_TASK_H