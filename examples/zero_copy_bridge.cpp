/* %%writefile zero_copy_bridge.cpp */


/**
 * @file zero_copy_bridge.cpp
 * @brief Zero-Copy, Read-Only Python/PyTorch Bridge for Physical AI Tactile Spinal Kernel.
 *
 * @details Exposes static C tactile buffers to high-level Python AI planners (VLA / PyTorch / RL)
 *          via pybind11 NumPy array views with zero memcpy overhead. Executes the full 3-tier
 *          spinal reflex pipeline (Layer 1 Cell Filter -> Layer 2 3D Tangent Curl Rerouter ->
 *          Layer 3 Incipient Slip Torque Compensator) and enforces read-only memory protection.
 *
 * Build:
 *   g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) \
 *       examples/zero_copy_bridge.cpp -o zc_bridge.so
 */

#include <cmath>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

extern "C" {
    #include "fluxmesh_3d_core.h"
    #include "fluxmesh_slip_torque.h"
}

namespace py = pybind11;

#define BRIDGE_RING_COUNT    4
#define BRIDGE_SECT_COUNT    4
#define BRIDGE_NUM_CHANNELS  (BRIDGE_RING_COUNT * BRIDGE_SECT_COUNT) /* 16-Ch Finger */
#define BRIDGE_PI            3.14159265358979323846

/* Static bare-metal state owned exclusively by the C spinal kernel */
static MeshTopo3D_ROM       g_topo_rom[BRIDGE_NUM_CHANNELS];
static TactileCell32        g_cells[BRIDGE_NUM_CHANNELS];
static MeshNode3D_64        g_nodes[BRIDGE_NUM_CHANNELS];
static float                g_tactile_layer1_out[BRIDGE_NUM_CHANNELS] = { 0.0f };
static MeshVec3D_64         g_tactile_layer2_vec[BRIDGE_NUM_CHANNELS];
static SlipTorqueController g_slip_ctrl;
static bool                 g_initialized = false;

/* Builds default 16-Ch cylindrical finger 3D geometry ROM on first initialization */
static void build_default_cylindrical_rom(void) {
    const double radius_mm = 10.0;
    const double pitch_mm  = 8.0;
    double pos[BRIDGE_NUM_CHANNELS][3];
    double norm[BRIDGE_NUM_CHANNELS][3];

    for (int r = 0; r < BRIDGE_RING_COUNT; ++r) {
        double z = r * pitch_mm;
        for (int s = 0; s < BRIDGE_SECT_COUNT; ++s) {
            int id = r * BRIDGE_SECT_COUNT + s;
            double theta = (2.0 * BRIDGE_PI * s) / BRIDGE_SECT_COUNT;
            norm[id][0] = std::cos(theta);
            norm[id][1] = std::sin(theta);
            norm[id][2] = 0.0;
            pos[id][0]  = radius_mm * norm[id][0];
            pos[id][1]  = radius_mm * norm[id][1];
            pos[id][2]  = z;
        }
    }

    const int dr[FLUXMESH_3D_MAX_NEIGHBORS] = { 0,  0, 1, -1, 1, -1 };
    const int ds[FLUXMESH_3D_MAX_NEIGHBORS] = { 1, -1, 0,  0, 1, -1 };

    for (int r = 0; r < BRIDGE_RING_COUNT; ++r) {
        for (int s = 0; s < BRIDGE_SECT_COUNT; ++s) {
            int id = r * BRIDGE_SECT_COUNT + s;
            g_topo_rom[id].nx = norm[id][0];
            g_topo_rom[id].ny = norm[id][1];
            g_topo_rom[id].nz = norm[id][2];
            g_topo_rom[id].px = pos[id][0];
            g_topo_rom[id].py = pos[id][1];
            g_topo_rom[id].pz = pos[id][2];

            for (int k = 0; k < FLUXMESH_3D_MAX_NEIGHBORS; ++k) {
                int nr = r + dr[k];
                int ns = (s + ds[k] + BRIDGE_SECT_COUNT) % BRIDGE_SECT_COUNT;
                if (nr < 0 || nr >= BRIDGE_RING_COUNT) {
                    g_topo_rom[id].nbr_idx[k] = FLUXMESH_3D_INVALID_IDX;
                    g_topo_rom[id].inv_d2[k]  = 0.0;
                    g_topo_rom[id].ux[k]      = 0.0;
                    g_topo_rom[id].uy[k]      = 0.0;
                    g_topo_rom[id].uz[k]      = 0.0;
                    continue;
                }
                int nid = nr * BRIDGE_SECT_COUNT + ns;
                double dx = pos[nid][0] - pos[id][0];
                double dy = pos[nid][1] - pos[id][1];
                double dz = pos[nid][2] - pos[id][2];
                double d2 = (dx * dx) + (dy * dy) + (dz * dz);
                double dist = std::sqrt(d2);

                g_topo_rom[id].nbr_idx[k] = (uint16_t)nid;
                g_topo_rom[id].inv_d2[k]  = 1.0 / d2;
                g_topo_rom[id].ux[k]      = dx / dist;
                g_topo_rom[id].uy[k]      = dy / dist;
                g_topo_rom[id].uz[k]      = dz / dist;
            }
        }
    }
}

/* Resets all runtime filter, mesh, and slip controller states in-place */
static void reset_runtime_states(void) {
    for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
        fluxmesh_3d_cell_init(&g_cells[i]);
        fluxmesh_3d_node_init(&g_nodes[i]);
        g_tactile_layer1_out[i] = 0.0f;
        g_tactile_layer2_vec[i] = { 0.0, 0.0, 0.0 };
    }
    fluxmesh_slip_ctrl_init(&g_slip_ctrl, 4.50);
}

static void ensure_init(void) {
    if (!g_initialized) {
        build_default_cylindrical_rom();
        reset_runtime_states();
        g_initialized = true;
    }
}

static py::array_t<float> get_tactile_readonly_view(float* raw_ptr, size_t n) {
    py::array_t<float> arr(
        {n},                                    /* Shape */
        {sizeof(float)},                        /* Stride */
        raw_ptr,                                /* Zero-copy C pointer */
        py::capsule(raw_ptr, [](void*) {})      /* No-op capsule: C retains ownership */
    );

    /* Enforce read-only flag so Python/PyTorch cannot corrupt C kernel state */
    py::detail::array_proxy(arr.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return arr;
}

/* Executes full 3-tier spinal reflex pipeline on raw sensor pointer */
static py::tuple run_3tier_kernel(const float* raw_ptr, double base_torque_nm) {
    for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
        g_tactile_layer1_out[i] = fluxmesh_3d_cell_step(
            &g_cells[i], raw_ptr[i], 0.9921f, 0.1253f
        );
    }
    for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
        g_tactile_layer2_vec[i] = fluxmesh_3d_core_step(
            &g_nodes[i], &g_topo_rom[i], g_tactile_layer1_out, BRIDGE_NUM_CHANNELS
        );
    }
    double safe_torque = fluxmesh_slip_torque_step(
        &g_slip_ctrl, g_topo_rom, g_tactile_layer2_vec, g_nodes, g_cells,
        BRIDGE_NUM_CHANNELS, base_torque_nm
    );
    return py::make_tuple(safe_torque, g_slip_ctrl.slip_score, g_slip_ctrl.active_cells);
}

PYBIND11_MODULE(zc_bridge, m) {
    m.doc() = "Zero-copy read-only NumPy bridge for Physical AI Tactile Spinal Kernel";

    /* 0. Deterministic in-place state reset for RL episode boundaries */
    m.def("reset", []() {
        ensure_init();
        reset_runtime_states();
    }, "Resets all runtime C kernel states in-place while preserving zero-copy pointers");

    /* 1. Scalar smoke-test helper (runs full 3-tier pipeline from synthetic scalar) */
    m.def("step_sim", [](float input_val) {
        ensure_init();
        float synthetic_in[BRIDGE_NUM_CHANNELS];
        for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
            synthetic_in[i] = input_val + (float)i * 0.1f;
        }
        return run_3tier_kernel(synthetic_in, 1.50);
    }, "Executes 1 tick of the full 3-tier pipeline from a synthetic scalar input");

    /* 2. Production RL / Simulator step (zero-copy NumPy input -> safe torque output) */
    m.def("step_full_pipeline", [](py::array_t<float, py::array::c_style | py::array::forcecast> raw_in, double rl_base_torque) {
        ensure_init();
        if (raw_in.size() != BRIDGE_NUM_CHANNELS) {
            throw std::invalid_argument("Expected 16-channel float32 tactile array");
        }
        return run_3tier_kernel(raw_in.data(), rl_base_torque);
    }, "Executes full 3-tier spinal reflex loop from a zero-copy NumPy sensor array");

    /* 3. Zero-copy, read-only NumPy view for PyTorch / VLA observation */
    m.def("get_tactile_view", []() {
        ensure_init();
        return get_tactile_readonly_view(g_tactile_layer1_out, BRIDGE_NUM_CHANNELS);
    }, "Returns a zero-copy, read-only NumPy view of the 16-Ch filtered tactile buffer");

    /* 4. Runtime VLA adaptive material gain setter with safety guards */
    m.def("set_vla_gains", [](double thresh, double gain, double decay) {
        ensure_init();
        return fluxmesh_slip_set_gains(&g_slip_ctrl, thresh, gain, decay);
    }, "Safely updates VLA adaptive gains with NaN & stability guards");

    m.def("get_active_gains", []() {
        ensure_init();
        return py::make_tuple(g_slip_ctrl.slip_threshold, g_slip_ctrl.grip_gain, g_slip_ctrl.decay_rate);
    }, "Returns currently active (slip_threshold, grip_gain, decay_rate) tuple");
}


 /* !g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) zero_copy_bridge.cpp -o zc_bridge.so */
