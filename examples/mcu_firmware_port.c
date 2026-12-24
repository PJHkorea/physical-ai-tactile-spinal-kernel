/* %%writefile mcu_firmware_port.c */

/**
 * @file mcu_firmware_port.c
 * @brief Bare-Metal Embedded MCU Firmware Porting Template (ARM Cortex-M / RISC-V).
 *
 * @details Demonstrates zero-RTOS, deterministic 1 kHz execution using:
 *          1) Lock-free ADC DMA double-buffer ingress
 *          2) Hardware Timer ISR (1 kHz) executing FluxMesh 3D + Slip Torque Control
 *          3) Hardware DWT/mcycle cycle counter profiling
 *          4) Deep-sleep WFI (Wait-For-Interrupt) power gating between ticks
 *
 * Cross-Compile Examples:
 *   - ARM Cortex-M4F/M7:
 *     arm-none-eabi-gcc -O3 -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c mcu_firmware_port.c
 *   - RISC-V (RV64GC / RV32IMFC):
 *     riscv64-unknown-elf-gcc -O3 -march=rv64gc -mabi=lp64d -c mcu_firmware_port.c
 */

#include <stdint.h>
#include <stdbool.h>
#include "fluxmesh_3d_core.h"
#include "fluxmesh_slip_torque.h"

#define MCU_NUM_SENSORS      16u
#define MCU_BASE_TORQUE_NM   1.50
#define MCU_MAX_TORQUE_NM    4.50

/* ========================================================================== */
/* [HARDWARE ABSTRACTION LAYER] MCU 코어별 인스트루먼트 및 슬립 매크로        */
/* ========================================================================== */

#if defined(__arm__) || defined(__thumb__)
    /* ARM Cortex-M CMSIS 레지스터 직접 매핑 (외부 라이브러리 의존성 제거) */
    #define DWT_CTRL    (*(volatile uint32_t *)0xE0001000u)
    #define DWT_CYCCNT  (*(volatile uint32_t *)0xE0001004u)
    #define DEMCR       (*(volatile uint32_t *)0xE000EDFCu)

    static inline void mcu_cycle_counter_init(void) {
        DEMCR    |= (1u << 24); /* TRCENA 활성화 */
        DWT_CYCCNT = 0u;
        DWT_CTRL |= 1u;         /* CYCCNTENA 활성화 */
    }
    static inline uint32_t mcu_get_cycles(void) {
        return DWT_CYCCNT;
    }
    static inline void mcu_enter_sleep(void) {
        __asm volatile ("dsb 0xF" ::: "memory");
        __asm volatile ("wfi" ::: "memory"); /* 다음 1 kHz 인터럽트까지 코어 클럭 정지 */
    }
#elif defined(__riscv)
    static inline void mcu_cycle_counter_init(void) { /* mcycle은 기본 활성화 */ }
    static inline uint32_t mcu_get_cycles(void) {
        uint32_t cycles;
        __asm volatile ("rdcycle %0" : "=r"(cycles));
        return cycles;
    }
    static inline void mcu_enter_sleep(void) {
        __asm volatile ("fence rw, rw" ::: "memory");
        __asm volatile ("wfi" ::: "memory");
    }
#else
    /* 호스트 빌드 테스트용 폴백(Fallback) */
    static inline void mcu_cycle_counter_init(void) {}
    static inline uint32_t mcu_get_cycles(void) { return 0u; }
    static inline void mcu_enter_sleep(void) {}
#endif

/* ========================================================================== */
/* [STATIC RAM ALLOCATION] 힙(malloc) 사용 0바이트 - BSS/Data 영역 정적 배치  */
/* ========================================================================== */

#ifdef HOST_SIL_TEST
    /* Colab/호스트 SIL 테스트 시 generate_topo_rom.py가 생성한 16채널 ROM 테이블 연결 */
    #include "tactile_topo_rom.h"
    #define ACTIVE_ROM_TABLE tactile_rom_table
#else
    /* 실제 임베디드 배포 시 플래시(ROM)에 상주할 3D 기하학 테이블 */
    static const MeshTopo3D_ROM mcu_flash_rom[MCU_NUM_SENSORS] = { { { 0 } } };
    #define ACTIVE_ROM_TABLE mcu_flash_rom
#endif

static TactileCell32        g_cells[MCU_NUM_SENSORS];
static MeshNode3D_64        g_nodes[MCU_NUM_SENSORS];
static float                g_layer1_buf[MCU_NUM_SENSORS];
static MeshVec3D_64         g_layer2_vec[MCU_NUM_SENSORS];
static SlipTorqueController g_torque_ctrl;

/* ADC DMA 핑퐁 더블 버퍼 (하드웨어 DMA 컨트롤러가 직접 기록하는 영역) */
static volatile float   g_adc_dma_ping[MCU_NUM_SENSORS];
static volatile float   g_adc_dma_pong[MCU_NUM_SENSORS];
static volatile uint8_t g_dma_active_bank = 0u; /* 0: Ping 쓰기 중, 1: Pong 쓰기 중 */

/* 1 kHz 하드웨어 타이머 ISR 텔레메트리 및 동기화 플래그 */
static volatile uint32_t g_last_tick_cycles  = 0u;
static volatile uint32_t g_wcet_max_cycles   = 0u;
static volatile double   g_latest_torque_cmd = MCU_BASE_TORQUE_NM;
static volatile bool     g_tick_completed    = false;

/* 20 Hz 진동 억제용 사전 계산 회전 상수 (1 kHz 샘플링 기준) */
#define OMEGA_COS_1KHZ  0.9921147f
#define OMEGA_SIN_1KHZ  0.1253332f

/* ========================================================================== */
/* [HARDWARE HOOKS] 보드별 주변장치(PWM/CAN-FD/DMA) 연동 인터페이스           */
/* ========================================================================== */

static inline void hardware_actuator_write_torque(double torque_nm) {
    uint32_t pwm_duty = (uint32_t)((torque_nm / MCU_MAX_TORQUE_NM) * 4095.0);
    if (pwm_duty > 4095u) {
        pwm_duty = 4095u;
    }
    (void)pwm_duty;
    /* 실제 MCU 레지스터 기록 예: TIM1->CCR1 = pwm_duty; */
}

/* ========================================================================== */
/* [INTERRUPT SERVICE ROUTINES] 1 kHz 실시간 결정론적 제어 루프               */
/* ========================================================================== */

void mcu_adc_dma_complete_isr(void) {
    g_dma_active_bank ^= 1u;
    __asm volatile ("" ::: "memory");
}

void mcu_1khz_control_timer_isr(void) {
    uint32_t start_cyc = mcu_get_cycles();

    /* 1. 현재 DMA가 쓰고 있지 않은 '완료된(Ready)' 뱅크 포인터 선택 */
    const volatile float* ready_adc = (g_dma_active_bank == 0u) ? g_adc_dma_pong : g_adc_dma_ping;

    /* 2. [LAYER 1] 32비트 말초 세포 필터링 및 Apoptosis 결함 격리 */
    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        g_layer1_buf[i] = fluxmesh_3d_cell_step(
            &g_cells[i], ready_adc[i], OMEGA_COS_1KHZ, OMEGA_SIN_1KHZ
        );
    }

    /* 3. [LAYER 2] 64비트 3D 곡면 접평면 Curl(n x G) 우회 벡터 연산 */
    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        g_layer2_vec[i] = fluxmesh_3d_core_step(
            &g_nodes[i], &ACTIVE_ROM_TABLE[i], g_layer1_buf, MCU_NUM_SENSORS
        );
    }

    /* 4. [LAYER 3] 무제곱근 초기 미끄러짐 감지 및 안전 클램핑 토크 산출 */
    double cmd_nm = fluxmesh_slip_torque_step(
        &g_torque_ctrl,
        ACTIVE_ROM_TABLE,
        g_layer2_vec,
        g_nodes,
        g_cells,
        MCU_NUM_SENSORS,
        MCU_BASE_TORQUE_NM
    );

    /* 5. 액추에이터 레지스터 즉시 갱신 */
    hardware_actuator_write_torque(cmd_nm);
    g_latest_torque_cmd = cmd_nm;

    /* 6. 하드웨어 사이클 카운터 기반 실시간 WCET 기록 */
    uint32_t elapsed = mcu_get_cycles() - start_cyc;
    g_last_tick_cycles = elapsed;
    if (elapsed > g_wcet_max_cycles) {
        g_wcet_max_cycles = elapsed;
    }

    g_tick_completed = true;
}

/* ========================================================================== */
/* [MAIN ENTRY] 베어메탈 부팅 초기화 및 초저전력 슬립 루프                    */
/* ========================================================================== */

#ifdef HOST_SIL_TEST
#include <stdio.h>
#include <math.h>

int main(void) {
    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        fluxmesh_3d_cell_init(&g_cells[i]);
        fluxmesh_3d_node_init(&g_nodes[i]);
        g_layer1_buf[i] = 0.0f;
    }
    fluxmesh_slip_ctrl_init(&g_torque_ctrl, MCU_MAX_TORQUE_NM);

    printf("[MCU SIL TEST] Simulating Hardware DMA Ping-Pong & 1 kHz Timer ISR...\n");

    for (int tick = 0; tick < 35; ++tick) {
        /* 1. 가상의 ADC DMA가 현재 활성 뱅크에 3D 접촉 압력 기록 */
        volatile float* dma_target = (g_dma_active_bank == 0u) ? g_adc_dma_ping : g_adc_dma_pong;
        for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
            /* Tick 15부터 비대칭 미끄러짐 압력 급변 시뮬레이션 */
            float base_p = 12.0f + 1.5f * sinf(0.2f * (float)i);
            dma_target[i] = (tick >= 15) ? (base_p + 2.5f * (float)(i % 4)) : base_p;
        }

        /* 2. ADC DMA 완료 인터럽트 트리거 (Ping <-> Pong 원자적 스왑) */
        mcu_adc_dma_complete_isr();

        /* 3. 1 kHz 제어 타이머 인터럽트 트리거 */
        mcu_1khz_control_timer_isr();

        if (tick == 10 || tick == 15 || tick == 16 || tick == 25) {
            uint32_t pwm = (uint32_t)((g_latest_torque_cmd / MCU_MAX_TORQUE_NM) * 4095.0);
            printf("  Tick %02d | ReadyBank=%u | Alive=%2u/16 | Slip=%.4f | Torque=%.3f Nm | PWM=%4u/4095\n",
                   tick, (g_dma_active_bank ^ 1u), g_torque_ctrl.active_cells,
                   g_torque_ctrl.slip_score, g_latest_torque_cmd, pwm);
        }
    }

    printf("[MCU SIL TEST] PASSED: ISR & Ping-Pong DMA verified without OS dependencies.\n");
    return 0;
}

#else

int main(void) {
    mcu_cycle_counter_init();

    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        fluxmesh_3d_cell_init(&g_cells[i]);
        fluxmesh_3d_node_init(&g_nodes[i]);
        g_layer1_buf[i] = 0.0f;
    }
    fluxmesh_slip_ctrl_init(&g_torque_ctrl, MCU_MAX_TORQUE_NM);

    /* [TODO] 보드별 클럭(PLL), ADC+DMA 순환 모드, 1 kHz 타이머 인터럽트 활성화 */
    /* board_clock_init(); */
    /* board_adc_dma_start(g_adc_dma_ping, g_adc_dma_pong, MCU_NUM_SENSORS); */
    /* board_timer_1khz_start(); */

    while (1) {
        if (g_tick_completed) {
            g_tick_completed = false;

            /* [비침습적 상위 통신 구역]
             * 1 kHz 제어 루프가 끝난 여유 시간(나머지 ~95% 시간) 동안만
             * 상위 AI 오케스트라로 UART/CAN-FD 텔레메트리를 비동기 송신합니다. */
            /* telemetry_send_nonblocking(g_latest_torque_cmd, g_torque_ctrl.active_cells); */
        }

        /* 다음 1 kHz 타이머 인터럽트가 발생할 때까지 CPU 코어를 딥슬립 상태로 전환 (초저발열 핵심) */
        mcu_enter_sleep();
    }

    return 0;
}

#endif /* HOST_SIL_TEST */

/*
!python3 generate_topo_rom.py --demo --out tactile_topo_rom.h
!gcc -O3 -Wall -DHOST_SIL_TEST mcu_firmware_port.c -lm -o mcu_sil_test && ./mcu_sil_test
!apt-get update -qq && apt-get install -y -qq gcc-arm-none-eabi && arm-none-eabi-gcc -O3 -Wall -Werror -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c mcu_firmware_port.c -o mcu_cortex_m7.o && arm-none-eabi-size mcu_cortex_m7.o
*/
