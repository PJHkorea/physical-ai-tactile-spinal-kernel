/* %%writefile main.c */


/**
 * @file main.c
 * @brief Complete 16-Ch 3D Tactile Verification: Micro 3D Curl + Macro Slip Torque & WCET
 *
 * @details Simulates a 4x4 cylindrical robotic finger tactile array (16 channels) across
 *          nominal grip, incipient object slip, single-sensor hardware saturation fault,
 *          and post-fault secondary slip scenarios, followed by a 100k-tick WCET benchmark.
 *
 * Compile & Run:
 *   gcc -O3 -Wall main.c -lm -o fluxmesh_3d_full_verify && ./fluxmesh_3d_full_verify
 */


#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "fluxmesh_3d_core.h"
#include "fluxmesh_slip_torque.h"

/* Cylindrical tactile sensor grid dimensions (4 axial rings x 4 radial sectors = 16 nodes) */
#define RING_COUNT   4
#define SECT_COUNT   4
#define NUM_SENSORS  (RING_COUNT * SECT_COUNT)

/* Physical geometry parameters of the cylindrical robotic phalanx */
#define FINGER_RADIUS_MM  10.0
#define RING_PITCH_MM     8.0
#define PI_VAL            3.14159265358979323846

/* Pre-computed 3D topological geometry lookup table (emulates immutable ROM) */
static MeshTopo3D_ROM finger_topo_rom[NUM_SENSORS];

/**
 * @brief Generates 3D Cartesian coordinates, outward surface normals, and 6-neighbor
 *        unit vectors for a closed cylindrical sensor array.
 */
static void build_cylindrical_finger_rom(void) {
    double pos[NUM_SENSORS][3];
    double norm[NUM_SENSORS][3];

    /* 1. Compute 3D positions and outward radial unit normals per node */
    for (int r = 0; r < RING_COUNT; ++r) {
        double z = r * RING_PITCH_MM;
        for (int s = 0; s < SECT_COUNT; ++s) {
            int id = r * SECT_COUNT + s;
            double theta = (2.0 * PI_VAL * s) / SECT_COUNT;

            norm[id][0] = cos(theta);
            norm[id][1] = sin(theta);
            norm[id][2] = 0.0;

            pos[id][0] = FINGER_RADIUS_MM * norm[id][0];
            pos[id][1] = FINGER_RADIUS_MM * norm[id][1];
            pos[id][2] = z;
        }
    }

    /* 2. Populate 6-neighbor adjacency (radial wrap-around, axial open-boundary) */
    const int dr[FLUXMESH_3D_MAX_NEIGHBORS] = {  0,  0,  1, -1,  1, -1 };
    const int ds[FLUXMESH_3D_MAX_NEIGHBORS] = {  1, -1,  0,  0,  1, -1 };

    for (int r = 0; r < RING_COUNT; ++r) {
        for (int s = 0; s < SECT_COUNT; ++s) {
            int id = r * SECT_COUNT + s;
            finger_topo_rom[id].nx = norm[id][0];
            finger_topo_rom[id].ny = norm[id][1];
            finger_topo_rom[id].nz = norm[id][2];
            finger_topo_rom[id].px = pos[id][0];
            finger_topo_rom[id].py = pos[id][1];
            finger_topo_rom[id].pz = pos[id][2];

            for (int k = 0; k < FLUXMESH_3D_MAX_NEIGHBORS; ++k) {
                int nr = r + dr[k];
                int ns = (s + ds[k] + SECT_COUNT) % SECT_COUNT;

                /* Axial boundary check: assign invalid sentinel index (0xFFFF) */
                if (nr < 0 || nr >= RING_COUNT) {
                    finger_topo_rom[id].nbr_idx[k] = FLUXMESH_3D_INVALID_IDX;
                    finger_topo_rom[id].inv_d2[k]  = 0.0;
                    finger_topo_rom[id].ux[k]      = 0.0;
                    finger_topo_rom[id].uy[k]      = 0.0;
                    finger_topo_rom[id].uz[k]      = 0.0;
                    continue;
                }

                int nid = nr * SECT_COUNT + ns;
                double dx = pos[nid][0] - pos[id][0];
                double dy = pos[nid][1] - pos[id][1];
                double dz = pos[nid][2] - pos[id][2];
                double d2 = (dx * dx) + (dy * dy) + (dz * dz);
                double dist = sqrt(d2);

                finger_topo_rom[id].nbr_idx[k] = (uint16_t)nid;
                finger_topo_rom[id].inv_d2[k]  = 1.0 / d2;
                finger_topo_rom[id].ux[k]      = dx / dist;
                finger_topo_rom[id].uy[k]      = dy / dist;
                finger_topo_rom[id].uz[k]      = dz / dist;
            }
        }
    }
}

/* Monotonic nanosecond wall-clock helper for WCET profiling */
static inline uint64_t get_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    build_cylindrical_finger_rom();

    /* Allocate zero-heap runtime state arrays for Layer 1, Layer 2, and Layer 3 */
    TactileCell32        cells[NUM_SENSORS];
    MeshNode3D_64         nodes[NUM_SENSORS];
    float                 layer1_out[NUM_SENSORS];
    MeshVec3D_64          layer2_vec[NUM_SENSORS];
    SlipTorqueController  torque_ctrl;

    for (int i = 0; i < NUM_SENSORS; ++i) {
        fluxmesh_3d_cell_init(&cells[i]);
        fluxmesh_3d_node_init(&nodes[i]);
        layer1_out[i] = 0.0f;
    }

    /* Actuator torque bounds (nominal baseline vs. hard safety clamp) */
    const double BASE_TORQUE_NM = 1.50;
    const double MAX_TORQUE_NM  = 4.50;
    fluxmesh_slip_ctrl_init(&torque_ctrl, MAX_TORQUE_NM);

    /* Layer 1 orthogonal filter angular velocity: 20 Hz center frequency at 1 kHz sampling */
    const float omega = (float)(2.0 * PI_VAL * 20.0 / 1000.0);
    const float cos_w = cosf(omega);
    const float sin_w = sinf(omega);

    printf("========================================================================================\n");
    printf(" [DUAL TELEMETRY VERIFICATION] Micro 3D Tangent Curl + Macro Slip Torque Control\n");
    printf("========================================================================================\n");

    const int FAULT_SENSOR = 6; /* Target fault injection node (Ring 1, Sector 2) */
    const int WATCH_SENSOR = 5; /* Adjacent observation node (Ring 1, Sector 1) */

    /* Execute 150-tick (150 ms @ 1 kHz) closed-loop fault & slip test sequence */
    for (int tick = 0; tick < 150; ++tick) {
        double z_center   = 1.5;
        double phi_center = 1.2;
        const char* phase_label = "Normal Steady Grip";

        if (tick >= 30 && tick <= 45) {
            double dt = (double)(tick - 30);
            z_center   = 1.5 - 0.14 * dt;
            phi_center = 1.2 + 0.22 * dt;
            phase_label = "EVENT 1: Incipient Slip";
        } else if (tick >= 46 && tick < 80) {
            phase_label = "Stabilized (Slow Release)";
        } else if (tick >= 80 && tick < 110) {
            phase_label = "EVENT 2: Sensor #6 Fault";
        } else if (tick >= 110 && tick <= 125) {
            double dt = (double)(tick - 110);
            z_center   = 1.5 - 0.16 * dt;
            phi_center = 1.2 - 0.25 * dt;
            phase_label = "EVENT 3: Fault + 2nd Slip";
        } else if (tick > 125) {
            phase_label = "Post-Fault Recovery Hold";
        }

        /* Layer 1: 16-channel peripheral state filtering and fault latch */
        for (int i = 0; i < NUM_SENSORS; ++i) {
            int r = i / SECT_COUNT;
            int s = i % SECT_COUNT;
            double theta = (2.0 * PI_VAL * s) / SECT_COUNT;

            double dz_err  = (double)r - z_center;
            double dphi    = sin(theta - phi_center);
            float raw_press = (float)(16.0 * exp(-0.6 * (dz_err * dz_err + dphi * dphi)));

            /* Inject sustained out-of-range saturation fault (2.0e6f) from Tick 80 */
            if (i == FAULT_SENSOR && tick >= 80) {
                raw_press = 2.0e6f;
            }
            layer1_out[i] = fluxmesh_3d_cell_step(&cells[i], raw_press, cos_w, sin_w);
        }

        /* Layer 2: 3D curved surface tangent-plane curl routing */
        for (int i = 0; i < NUM_SENSORS; ++i) {
            layer2_vec[i] = fluxmesh_3d_core_step(&nodes[i], &finger_topo_rom[i], layer1_out, NUM_SENSORS);
        }

        /* Layer 3: Incipient slip detection and bounded torque compensation */
        double cmd_torque = fluxmesh_slip_torque_step(
            &torque_ctrl, finger_topo_rom, layer2_vec, nodes, cells, NUM_SENSORS, BASE_TORQUE_NM
        );

        /* Telemetry output: micro 3D curl orthogonality and macro torque response */
        if (tick % 5 == 0 || tick == 31 || tick == 80 || tick == 91 || tick == 112) {
            MeshVec3D_64 v = layer2_vec[WATCH_SENSOR];
            double dot_n_v = (finger_topo_rom[WATCH_SENSOR].nx * v.dx) +
                             (finger_topo_rom[WATCH_SENSOR].ny * v.dy) +
                             (finger_topo_rom[WATCH_SENSOR].nz * v.dz);

            printf("[Tick %03d | %-25s] Alive:%2u/16 | Slip:%.5f | Torque:%5.3f Nm (+%5.3f)\n",
                   tick, phase_label, torque_ctrl.active_cells,
                   torque_ctrl.slip_score, cmd_torque, torque_ctrl.torque_boost_nm);
            printf("   └─ WatchCell(#5) Reroute:%s | 3D Curl=(%+.5f, %+.5f, %+.5f) | OrthoErr=%.1e\n",
                   nodes[WATCH_SENSOR].rerouting ? "ACTIVE" : "NORMAL",
                   v.dx, v.dy, v.dz, fabs(dot_n_v));
        }
    }

    /* ========================================================================== */
    /* [FULL CLOSED-LOOP WCET BENCHMARK] 100,000 Ticks (3D Core + Slip Torque)    */
    /* ========================================================================== */
    const uint64_t BENCH_TICKS = 100000ULL;
    volatile double sink = 0.0; /* Volatile sink prevents compiler dead-code elimination */

    uint64_t t0 = get_now_ns();
    for (uint64_t t = 0; t < BENCH_TICKS; ++t) {
        float sim_in = 14.0f + (float)(t & 0x07);
        for (int i = 0; i < NUM_SENSORS; ++i) {
            layer1_out[i] = fluxmesh_3d_cell_step(&cells[i], sim_in, cos_w, sin_w);
        }
        for (int i = 0; i < NUM_SENSORS; ++i) {
            layer2_vec[i] = fluxmesh_3d_core_step(&nodes[i], &finger_topo_rom[i], layer1_out, NUM_SENSORS);
        }
        sink += fluxmesh_slip_torque_step(
            &torque_ctrl, finger_topo_rom, layer2_vec, nodes, cells, NUM_SENSORS, BASE_TORQUE_NM
        );
    }
    uint64_t t1 = get_now_ns();

    double avg_ns     = (double)(t1 - t0) / (double)BENCH_TICKS;
    double budget_pct = (avg_ns / 1000000.0) * 100.0;

    printf("----------------------------------------------------------------------------------------\n");
    printf(" [CLOSED-LOOP WCET] 100,000 Ticks (16-Ch 3D Mesh + Slip Torque Control)\n");
    printf(" -> Avg Full-Loop Latency : %.2f ns / tick (1 kHz Budget Usage: %.4f %%)\n",
           avg_ns, budget_pct);
    printf(" -> Anti-DCE Sink         : %.6f\n", sink);
    printf("========================================================================================\n");

    return 0;
}



/* !gcc -O3 -Wall main.c -lm -o fluxmesh_3d_full_verify && ./fluxmesh_3d_full_verify */
