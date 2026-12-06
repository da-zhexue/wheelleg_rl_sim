#include "task_init.h"
#include "cmsis_os2.h"
#include "robot_config.h"
#include "chassis.h"
#include "observe_task.h"
osThreadId_t chassisTaskHandle;
osThreadId_t chassisUploadTaskHandle;
osThreadId_t observe_taskHandle;

/* 控制环：1 kHz 硬实时，优先级高于状态回传任务、低于 observe_task（后者保持原优先级），
 * 栈 4 KB（局部量不多，余量留给浮点运算与 CAN 发送）。 */
const osThreadAttr_t chassisTask_attr = {
    .name = "chassisTask",
    .stack_size = 1024 * 4,
    .priority = (osPriority_t) osPriorityAboveNormal,
};

/* 状态回传：200 Hz，纯 USB 发送，丢了也不影响控制，所以放到最低优先级，
 * 保证它不会把 1 kHz 控制环挤掉。 */
const osThreadAttr_t chassisUploadTask_attr = {
    .name = "chassisUploadTask",
    .stack_size = 512 * 4,
    .priority = (osPriority_t) osPriorityBelowNormal,
};
const osThreadAttr_t observeTask_attr = {
    .name = "observeTask",
    .stack_size = 512 * 4,
    .priority = (osPriority_t) osPriorityHigh,
  };
void task_init()
{
#ifdef CHASSIS
    chassisTaskHandle = osThreadNew(chassis_task, NULL, &chassisTask_attr);
    chassisUploadTaskHandle = osThreadNew(chassis_upload_task, NULL, &chassisUploadTask_attr);
    observe_taskHandle = osThreadNew(Observe_Task, NULL, &observeTask_attr);
#else
#endif

}
