#include <stdio.h>
#include <stddef.h>
#include <nvml.h>
int main(void) {
    printf("{\"sample_size\":%zu,\"info_size\":%zu,\"version\":%u,\"offsets\":{\"timeStamp\":%zu,\"pid\":%zu,\"smUtil\":%zu,\"memUtil\":%zu,\"encUtil\":%zu,\"decUtil\":%zu,\"jpgUtil\":%zu,\"ofaUtil\":%zu},\"info_offsets\":{\"version\":%zu,\"processSamplesCount\":%zu,\"lastSeenTimeStamp\":%zu,\"procUtilArray\":%zu}}\n",
        sizeof(nvmlProcessUtilizationInfo_v1_t),
        sizeof(nvmlProcessesUtilizationInfo_t),
        nvmlProcessesUtilizationInfo_v1,
        offsetof(nvmlProcessUtilizationInfo_v1_t,timeStamp),
        offsetof(nvmlProcessUtilizationInfo_v1_t,pid),
        offsetof(nvmlProcessUtilizationInfo_v1_t,smUtil),
        offsetof(nvmlProcessUtilizationInfo_v1_t,memUtil),
        offsetof(nvmlProcessUtilizationInfo_v1_t,encUtil),
        offsetof(nvmlProcessUtilizationInfo_v1_t,decUtil),
        offsetof(nvmlProcessUtilizationInfo_v1_t,jpgUtil),
        offsetof(nvmlProcessUtilizationInfo_v1_t,ofaUtil),
        offsetof(nvmlProcessesUtilizationInfo_t,version),
        offsetof(nvmlProcessesUtilizationInfo_t,processSamplesCount),
        offsetof(nvmlProcessesUtilizationInfo_t,lastSeenTimeStamp),
        offsetof(nvmlProcessesUtilizationInfo_t,procUtilArray));
    return 0;
}
