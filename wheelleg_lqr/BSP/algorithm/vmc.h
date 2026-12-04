#ifndef DAMIAO_VMC_H
#define DAMIAO_VMC_H

#include "typedef.h"

#define LEFT 0
#define RIGHT 1

/* 菱形四杆腿的几何参数（单位 m），与仿真 urdf/MuJoCo/robot/robot.xml
 * 导出的真实整机尺寸一致：
 *   l1 = l4 = 0.0725   髋关节 -> 膝关节（大腿）
 *   l2 = l3 = 0.1400   膝关节 -> 轮心（小腿）
 *   l5      = 0.0790   同一腿两个髋关节 A/E 的前后间距
 * 轮心 C 取两圆的下方交点（膝盖朝上的装配姿态），L0 即真实的虚拟腿长。 */
typedef struct
{
    /*左右两腿的公共参数，固定不变*/
    float l5;//AE长度 //单位为m
    float l1;//单位为m
    float l2;//单位为m
    float l3;//单位为m
    float l4;//单位为m

    float XB, YB;//B点的坐标
    float XD, YD;//D点的坐标

    float XC, YC;//C点的直角坐标
    float L0, phi0;//C点的极坐标
    float alpha;
    float d_alpha;

    float lBD; // BD两点的距离

    float d_phi0; // 现在C点角度phi0的变换率
    float last_phi0; // 上一次C点角度，用于计算角度phi0的变换率d_phi0

    float A0, B0, C0; // 中间变量
    float phi2, phi3;
    float phi1, phi4;

    float j11, j12, j21, j22; // 笛卡尔空间力到关节空间的力的雅可比矩阵系数
    float torque_set[2];

    float F0;
    float Tp;
    float F02;

    float theta;
    float d_theta; // theta的一阶导数
    float last_d_theta;
    float dd_theta; // theta的二阶导数

    float d_L0; // L0的一阶导数
    float dd_L0; // L0的二阶导数
    float last_L0;
    float last_d_L0;

    float FN; // 支持力

    uint8_t first_flag;
    uint8_t leg_flag; // 腿长完成标志
} vmc_leg_t;

void VMC_init(vmc_leg_t *vmc, fp32 l1, fp32 l2, fp32 l5);
void VMC_calc_1(vmc_leg_t *vmc, fp32 Pitch, fp32 PithGyro, fp32 dt);
void VMC_calc_2(vmc_leg_t *vmc);
uint8_t ground_detection(vmc_leg_t *vmc, fp32 g);
vmc_leg_t *Get_VMC_Leg(uint8_t leg);

#endif //DAMIAO_VMC_H