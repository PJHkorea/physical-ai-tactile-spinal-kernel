/* %%writefile zero_copy_bridge.cpp */

/**
 * @file zero_copy_bridge.cpp
 * @brief Zero-Copy, Read-Only Python/PyTorch Bridge for Physical AI Tactile Spinal Kernel.
 *
 * @details Exposes static C tactile buffers to high-level Python AI planners (VLA / PyTorch)
 *          via pybind11 NumPy array views with zero memcpy overhead. Enforces read-only
 *          memory flags on the Python side to prevent accidental state corruption and
 *          routes runtime material gain updates through fluxmesh_slip_set_gains().
 *
 * Build:
 *   g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) \
 *       examples/zero_copy_bridge.cpp -o zc_bridge.so
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

extern "C" {
    #include "fluxmesh_3d_core.h"
    #include "fluxmesh_slip_torque.h"
}

namespace py = pybind11;

#define BRIDGE_NUM_CHANNELS 80

/* Actual static memory owned by C spinal kernel */
static TactileCell32        g_cells[BRIDGE_NUM_CHANNELS];
static float                g_tactile_layer1_out[BRIDGE_NUM_CHANNELS] = { 0.0f };
static SlipTorqueController g_slip_ctrl;
static bool                 g_initialized = false;

static void ensure_init(void) {
    if (!g_initialized) {
        for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
            fluxmesh_3d_cell_init(&g_cells[i]);
        }
        fluxmesh_slip_ctrl_init(&g_slip_ctrl, 4.50);
        g_initialized = true;
    }
}

py::array_t<float> get_tactile_readonly_view(float* raw_ptr, size_t n) {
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

PYBIND11_MODULE(zc_bridge, m) {
    m.doc() = "Zero-copy read-only NumPy bridge for Physical AI Tactile Spinal Kernel";

    m.def("step_sim", [](float input_val) {
        ensure_init();
        for (int i = 0; i < BRIDGE_NUM_CHANNELS; ++i) {
            g_tactile_layer1_out[i] = fluxmesh_3d_cell_step(
                &g_cells[i], input_val + (float)i * 0.1f, 0.9921f, 0.1253f
            );
        }
    }, "Runs 1 tick of Layer 1 filtering into the static C buffer");

    m.def("get_tactile_view", []() {
        ensure_init();
        return get_tactile_readonly_view(g_tactile_layer1_out, BRIDGE_NUM_CHANNELS);
    }, "Returns a zero-copy, read-only NumPy view of the 80-Ch tactile buffer");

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
