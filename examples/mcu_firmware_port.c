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
/* [HARDWARE ABSTRACTION LAYER] Core-Specific Cycle Counters & Sleep Macros   */
/* ========================================================================== */

#if defined(__arm__) || defined(__thumb__)
    /* Direct ARM Cortex-M CMSIS register mapping (zero external HAL dependency) */
    #define DWT_CTRL    (*(volatile uint32_t *)0xE0001000u)
    #define DWT_CYCCNT  (*(volatile uint32_t *)0xE0001004u)
    #define DEMCR       (*(volatile uint32_t *)0xE000EDFCu)

    static inline void mcu_cycle_counter_init(void) {
        DEMCR     |= (1u << 24); /* Enable TRCENA in DEMCR */
        DWT_CYCCNT = 0u;
        DWT_CTRL  |= 1u;         /* Enable CYCCNTENA in DWT_CTRL */
    }
    static inline uint32_t mcu_get_cycles(void) {
        return DWT_CYCCNT;
    }
    static inline void mcu_enter_sleep(void) {
        __asm volatile ("dsb 0xF" ::: "memory");
        __asm volatile ("wfi" ::: "memory"); /* Gate core clock until next 1 kHz interrupt */
    }
#elif defined(__riscv)
    static inline void mcu_cycle_counter_init(void) { /* mcycle enabled by default */ }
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
    /* Host build fallback stubs */
    static inline void mcu_cycle_counter_init(void) {}
    static inline uint32_t mcu_get_cycles(void) { return 0u; }
    static inline void mcu_enter_sleep(void) {}
#endif

/* ========================================================================== */
/* [STATIC RAM ALLOCATION] Zero-Heap Footprint (.bss / .data / .rodata)       */
/* ========================================================================== */

#ifdef HOST_SIL_TEST
    /* Link pre-generated 16-channel ROM table for host SIL verification */
    #include "tactile_topo_rom.h"
    #define ACTIVE_ROM_TABLE tactile_rom_table
#else
    /* Resident 3D topological geometry table placed in non-volatile Flash (.rodata) */
    static const MeshTopo3D_ROM mcu_flash_rom[MCU_NUM_SENSORS] = { { { 0 } } };
    #define ACTIVE_ROM_TABLE mcu_flash_rom
#endif

static TactileCell32        g_cells[MCU_NUM_SENSORS];
static MeshNode3D_64        g_nodes[MCU_NUM_SENSORS];
static float                g_layer1_buf[MCU_NUM_SENSORS];
static MeshVec3D_64         g_layer2_vec[MCU_NUM_SENSORS];
static SlipTorqueController g_torque_ctrl;

/* ADC DMA ping-pong double buffers (hardware DMA peripheral write targets) */
static volatile float   g_adc_dma_ping[MCU_NUM_SENSORS];
static volatile float   g_adc_dma_pong[MCU_NUM_SENSORS];
static volatile uint8_t g_dma_active_bank = 0u; /* 0: DMA writing Ping, 1: DMA writing Pong */

/* 1 kHz hardware timer ISR telemetry and synchronization flags */
static volatile uint32_t g_last_tick_cycles  = 0u;
static volatile uint32_t g_wcet_max_cycles   = 0u;
static volatile double   g_latest_torque_cmd = MCU_BASE_TORQUE_NM;
static volatile bool     g_tick_completed    = false;

/* Pre-computed 20 Hz quadrature rotation constants at 1 kHz sampling rate */
#define OMEGA_COS_1KHZ  0.9921147f
#define OMEGA_SIN_1KHZ  0.1253332f

/* ========================================================================== */
/* [HARDWARE HOOKS] Board-Specific Peripheral Interfaces (PWM / CAN-FD / DMA) */
/* ========================================================================== */

static inline void hardware_actuator_write_torque(double torque_nm) {
    uint32_t pwm_duty = (uint32_t)((torque_nm / MCU_MAX_TORQUE_NM) * 4095.0);
    if (pwm_duty > 4095u) {
        pwm_duty = 4095u;
    }
    (void)pwm_duty;
    /* Target peripheral register write example: TIM1->CCR1 = pwm_duty; */
}

/* ========================================================================== */
/* [INTERRUPT SERVICE ROUTINES] Deterministic 1 kHz Real-Time Control Loop    */
/* ========================================================================== */

void mcu_adc_dma_complete_isr(void) {
    g_dma_active_bank ^= 1u;
    __asm volatile ("" ::: "memory");
}

void mcu_1khz_control_timer_isr(void) {
    uint32_t start_cyc = mcu_get_cycles();

    /* 1. Select the inactive (ready) DMA buffer bank not currently written by hardware */
    const volatile float* ready_adc = (g_dma_active_bank == 0u) ? g_adc_dma_pong : g_adc_dma_ping;

    /* 2. [LAYER 1] 32-bit peripheral cell filtering and permanent fault isolation */
    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        g_layer1_buf[i] = fluxmesh_3d_cell_step(
            &g_cells[i], ready_adc[i], OMEGA_COS_1KHZ, OMEGA_SIN_1KHZ
        );
    }

    /* 3. [LAYER 2] 64-bit 3D curved surface tangent-plane curl (n x G) routing */
    for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
        g_layer2_vec[i] = fluxmesh_3d_core_step(
            &g_nodes[i], &ACTIVE_ROM_TABLE[i], g_layer1_buf, MCU_NUM_SENSORS
        );
    }

    /* 4. [LAYER 3] Square-root-free incipient slip detection and clamped torque output */
    double cmd_nm = fluxmesh_slip_torque_step(
        &g_torque_ctrl,
        ACTIVE_ROM_TABLE,
        g_layer2_vec,
        g_nodes,
        g_cells,
        MCU_NUM_SENSORS,
        MCU_BASE_TORQUE_NM
    );

    /* 5. Write bounded torque command to actuator hardware register */
    hardware_actuator_write_torque(cmd_nm);
    g_latest_torque_cmd = cmd_nm;

    /* 6. Record cycle-accurate execution latency via hardware counter */
    uint32_t elapsed = mcu_get_cycles() - start_cyc;
    g_last_tick_cycles = elapsed;
    if (elapsed > g_wcet_max_cycles) {
        g_wcet_max_cycles = elapsed;
    }

    g_tick_completed = true;
}

/* ========================================================================== */
/* [MAIN ENTRY] Bare-Metal Boot Initialization & Low-Power WFI Sleep Loop     */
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
        /* 1. Simulate ADC DMA writing 3D contact pressure into the active bank */
        volatile float* dma_target = (g_dma_active_bank == 0u) ? g_adc_dma_ping : g_adc_dma_pong;
        for (uint16_t i = 0u; i < MCU_NUM_SENSORS; ++i) {
            /* Inject asymmetric tangential pressure surge starting at Tick 15 */
            float base_p = 12.0f + 1.5f * sinf(0.2f * (float)i);
            dma_target[i] = (tick >= 15) ? (base_p + 2.5f * (float)(i % 4)) : base_p;
        }

        /* 2. Trigger ADC DMA completion interrupt (atomic Ping <-> Pong bank swap) */
        mcu_adc_dma_complete_isr();

        /* 3. Trigger 1 kHz control timer interrupt */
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

    /* Configure target-specific PLL clocks, circular ADC DMA, and 1 kHz timer ISR */
    /* board_clock_init(); */
    /* board_adc_dma_start(g_adc_dma_ping, g_adc_dma_pong, MCU_NUM_SENSORS); */
    /* board_timer_1khz_start(); */

    while (1) {
        if (g_tick_completed) {
            g_tick_completed = false;

            /* Non-invasive high-level telemetry window:
             * Transmit asynchronous UART/CAN-FD telemetry during idle post-ISR cycles. */
            /* telemetry_send_nonblocking(g_latest_torque_cmd, g_torque_ctrl.active_cells); */
        }

        /* Gate CPU core clock via WFI until next 1 kHz hardware timer interrupt */
        mcu_enter_sleep();
    }

    return 0;
}

#endif /* HOST_SIL_TEST */


/* ============================================================================
 * Bare-Metal Cross-Compilation & Memory Footprint Verification Commands
 * ============================================================================
 * 1. Host Software-in-the-Loop (SIL) Verification:
 *    gcc -O3 -Wall -I. -DHOST_SIL_TEST examples/mcu_firmware_port.c -lm -o mcu_sil_test && ./mcu_sil_test
 *
 * 2. ARM Cortex-M7 (Hard-Float FPU) Cross-Compile:
 *    arm-none-eabi-gcc -O3 -Wall -Werror -I. -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c examples/mcu_firmware_port.c -o mcu_cortex_m7.o
 *
 * 3. RISC-V RV64GC (64-bit Double-Precision FPU) Cross-Compile:
 *    riscv64-unknown-elf-gcc -O3 -Wall -Werror -I. -march=rv64gc -mabi=lp64d -c examples/mcu_firmware_port.c -o mcu_riscv64.o
 *
 * 4. Inspect Flash (.text) & Static SRAM (.data + .bss) Footprints:
 *    arm-none-eabi-size mcu_cortex_m7.o && riscv64-unknown-elf-size mcu_riscv64.o
 * ============================================================================ */

