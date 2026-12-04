#include "vmc.h"
#include "arm_math.h"

static vmc_leg_t leg_left, leg_right;

void VMC_init(vmc_leg_t *vmc, const fp32 l1, const fp32 l2, const fp32 l5)
{
    vmc->l1 = l1;       // 大腿，髋关节 A/E -> 膝关节 B/D
    vmc->l2 = l2;       // 小腿，膝关节 B/D -> 轮心 C
    vmc->l3 = l2;
    vmc->l4 = l1;
    vmc->l5 = l5;       // 两个髋关节 A/E 的前后间距
}

void VMC_calc_1(vmc_leg_t *vmc, const fp32 pitch, const fp32 pitchgyro, const fp32 dt)
{
    static float Pitch=0.0f;
    static float PithGyro=0.0f;
    Pitch = pitch;
    PithGyro =  pitchgyro;

    vmc->YD = vmc->l4 * arm_sin_f32(vmc->phi4);//D的y坐标
    vmc->YB = vmc->l1 * arm_sin_f32(vmc->phi1);//B的y坐标
    vmc->XD = vmc->l5 + vmc->l4 * arm_cos_f32(vmc->phi4);//D的x坐标
    vmc->XB = vmc->l1 * arm_cos_f32(vmc->phi1); //B的x坐标

    vmc->lBD = sqrtf((vmc->XD - vmc->XB) * (vmc->XD - vmc->XB) + (vmc->YD -vmc-> YB) * (vmc->YD - vmc->YB));

    vmc->A0 = 2.0f * vmc->l2*(vmc->XD - vmc->XB);
    vmc->B0 = 2.0f * vmc->l2*(vmc->YD - vmc->YB);
    vmc->C0 = vmc->l2 * vmc->l2 + vmc->lBD * vmc->lBD - vmc->l3 * vmc->l3;
    /* C 点是两个以 B、D 为圆心的圆的交点，取“远离髋关节”的那一个（该腿膝盖朝上、
     * 轮心在下方）。根号项取负号才是真实的装配支路；取正号得到的是镜像解，
     * 其 L0 与真实腿长反相（会让腿长 PID 变成正反馈）。 */
    const fp32 disc = vmc->A0 * vmc->A0 + vmc->B0 * vmc->B0 - vmc->C0 * vmc->C0;
    vmc->phi2 = 2.0f * atan2f((vmc->B0 - sqrtf(disc > 0.0f ? disc : 0.0f)), (vmc->A0 + vmc->C0));
    vmc->phi3 = atan2f(vmc->YB - vmc->YD + vmc->l2 * arm_sin_f32(vmc->phi2), vmc->XB - vmc->XD + vmc->l2 * arm_cos_f32(vmc->phi2));
    //C点直角坐标
    vmc->XC = vmc->l1*arm_cos_f32(vmc->phi1) + vmc->l2 * arm_cos_f32(vmc->phi2);
    vmc->YC = vmc->l1*arm_sin_f32(vmc->phi1) + vmc->l2 * arm_sin_f32(vmc->phi2);
    //C点极坐标
    vmc->L0 = sqrtf((vmc->XC - vmc->l5/2.0f) * (vmc->XC - vmc->l5 / 2.0f) + vmc->YC * vmc->YC);

    vmc->phi0 = atan2f(vmc->YC, (vmc->XC - vmc->l5/2.0f));
    vmc->alpha = PI/2.0f + vmc->phi0;   // 腿摆角：向前为正，与仿真 FK 的 leg_angle 一致

    if(vmc->first_flag == 0)
    {
        vmc->last_phi0 = vmc->phi0 ;
        vmc->first_flag = 1;
    }
    vmc->d_phi0 = (vmc->phi0 - vmc->last_phi0) / dt;//计算phi0变化率，d_phi0用于计算lqr需要的d_theta
    vmc->d_alpha = vmc->d_phi0;         // 腿摆角速度，观测器用它把轮速换算到车体速度

    /* LQR 状态：[腿摆角+俯仰] 及其角速度（与仿真 controller.py 的定义逐位一致）。
     * 入参 Pitch 由 chassis_feedback_update 统一成“抬头为正”（见 IMU_PITCH_SIGN）。 */
    vmc->theta = vmc->alpha + Pitch;
    vmc->d_theta = vmc->d_alpha + PithGyro;

    vmc->last_phi0 = vmc->phi0 ;

    vmc->d_L0 = (vmc->L0 - vmc->last_L0) / dt;//腿长L0的一阶导数
    vmc->dd_L0 = (vmc->d_L0 - vmc->last_d_L0) / dt;//腿长L0的二阶导数

    vmc->last_d_L0 = vmc->d_L0;
    vmc->last_L0 = vmc->L0;

    vmc->dd_theta = (vmc->d_theta - vmc->last_d_theta) / dt;
    vmc->last_d_theta = vmc->d_theta;
}

void VMC_calc_2(vmc_leg_t *vmc)
{
    vmc->j11 = (vmc->l1 * arm_sin_f32(vmc->phi0-vmc->phi3) * arm_sin_f32(vmc->phi1-vmc->phi2)) / arm_sin_f32(vmc->phi3-vmc->phi2);
    vmc->j12 = (vmc->l1 * arm_cos_f32(vmc->phi0-vmc->phi3) * arm_sin_f32(vmc->phi1-vmc->phi2)) / (vmc->L0*arm_sin_f32(vmc->phi3-vmc->phi2));
    vmc->j21 = (vmc->l4 * arm_sin_f32(vmc->phi0-vmc->phi2) * arm_sin_f32(vmc->phi3-vmc->phi4)) / arm_sin_f32(vmc->phi3-vmc->phi2);
    vmc->j22 = (vmc->l4 * arm_cos_f32(vmc->phi0-vmc->phi2) * arm_sin_f32(vmc->phi3-vmc->phi4)) / (vmc->L0*arm_sin_f32(vmc->phi3-vmc->phi2));

    vmc->torque_set[0]=vmc->j11 * vmc->F0 + vmc->j12 * vmc->Tp;
    vmc->torque_set[1]=vmc->j21 * vmc->F0 + vmc->j22 * vmc->Tp;
    if (vmc->phi2 == vmc->phi3)
    {
        vmc->torque_set[0] = 0.0f;
        vmc->torque_set[1] = 0.0f;
    }
}

static fp32 aver[2][4];
uint8_t ground_detection(vmc_leg_t *vmc, const fp32 g) // 离地检测
{
    const uint8_t leg = (vmc == &leg_left) ? LEFT : RIGHT;
    vmc->FN = vmc->F0 * arm_cos_f32(vmc->theta) + vmc->Tp * arm_sin_f32(vmc->theta) / vmc->L0 +
        0.6f * (g-vmc->dd_L0 * arm_cos_f32(vmc->theta) + 2.0f * vmc->d_L0 * vmc->d_theta * arm_sin_f32(vmc->theta) +
            vmc->L0 * vmc->dd_theta * arm_sin_f32(vmc->theta) + vmc->L0 * vmc->d_theta * vmc->d_theta * arm_cos_f32(vmc->theta));


    aver[leg][0]=aver[leg][1];
    aver[leg][1]=aver[leg][2];
    aver[leg][2]=aver[leg][3];
    aver[leg][3]=vmc->FN;

    const fp32 aver_fn=0.25f*aver[leg][0]+0.25f*aver[leg][1]+0.25f*aver[leg][2]+0.25f*aver[leg][3];//对支持力进行均值滤波

    if(aver_fn<3.0f)
        return 1;

    return 0;
}

vmc_leg_t *Get_VMC_Leg(const uint8_t leg)
{
    if (leg == LEFT)
        return &leg_left;
    if (leg == RIGHT)
        return &leg_right;

    return NULL;
}