/* %%writefile test_gain_guards.c  */
/**
 * @file test_gain_guards.c
 * @brief Unit verification for runtime VLA gain bounds & IEEE-754 NaN rejection
 *        in fluxmesh_slip_set_gains().
 *
 * Compile & Run:
 *   gcc -O3 -Wall test_gain_guards.c -lm -o test_gain_guards && ./test_gain_guards
 */

#include <stdio.h>
#include <assert.h>
#include <math.h>
#include "fluxmesh_slip_torque.h"

int main(void) {
    SlipTorqueController ctrl;
    fluxmesh_slip_ctrl_init(&ctrl, 4.50);

    printf("========================================================================================\n");
    printf(" [UNIT TEST] Runtime VLA Gain Guard & Stability Bounds Verification\n");
    printf("========================================================================================\n");

    /* 1. Valid Material Preset Update (e.g., Fragile Glassware) */
    bool ok_valid = fluxmesh_slip_set_gains(&ctrl, 0.08, 1.10, 0.990);
    assert(ok_valid == true);
    assert(fabs(ctrl.slip_threshold - 0.08) < 1e-12);
    assert(fabs(ctrl.grip_gain      - 1.10) < 1e-12);
    assert(fabs(ctrl.decay_rate     - 0.990) < 1e-12);
    printf("[PASS] 1. Valid VLA Preset Applied    -> Thresh=%.4f | Gain=%.4f | Decay=%.4f\n",
           ctrl.slip_threshold, ctrl.grip_gain, ctrl.decay_rate);

    /* 2. IEEE-754 NaN Injection Guard (Must reject and preserve previous valid state) */
    const double nan_val = 0.0 / 0.0;
    bool ok_nan1 = fluxmesh_slip_set_gains(&ctrl, nan_val, 2.00, 0.995);
    bool ok_nan2 = fluxmesh_slip_set_gains(&ctrl, 0.15, nan_val, 0.995);
    bool ok_nan3 = fluxmesh_slip_set_gains(&ctrl, 0.15, 2.00, nan_val);
    assert(!ok_nan1 && !ok_nan2 && !ok_nan3);
    assert(fabs(ctrl.slip_threshold - 0.08) < 1e-12);
    assert(fabs(ctrl.grip_gain      - 1.10) < 1e-12);
    assert(fabs(ctrl.decay_rate     - 0.990) < 1e-12);
    printf("[PASS] 2. IEEE-754 NaN Rejected       -> State Preserved (Thresh=%.4f, Decay=%.4f)\n",
           ctrl.slip_threshold, ctrl.decay_rate);

    /* 3. Exponential Divergence Guard (decay_rate = 1.50 must clamp to <= 0.9999) */
    bool ok_clamp_hi = fluxmesh_slip_set_gains(&ctrl, 50.0, 99.0, 1.50);
    assert(ok_clamp_hi == true);
    assert(fabs(ctrl.slip_threshold - FLUXMESH_MAX_SLIP_THRESHOLD) < 1e-12);
    assert(fabs(ctrl.grip_gain      - FLUXMESH_MAX_GRIP_GAIN)      < 1e-12);
    assert(fabs(ctrl.decay_rate     - FLUXMESH_MAX_DECAY_RATE)     < 1e-12);
    assert(ctrl.decay_rate < 1.0);
    printf("[PASS] 3. Upper Bound & Decay Clamped -> Thresh=%.4f | Gain=%.4f | Decay=%.4f (< 1.0)\n",
           ctrl.slip_threshold, ctrl.grip_gain, ctrl.decay_rate);

    /* 4. Negative & Zero Lower Bound Guard */
    bool ok_clamp_lo = fluxmesh_slip_set_gains(&ctrl, -1.0, -5.0, -0.5);
    assert(ok_clamp_lo == true);
    assert(fabs(ctrl.slip_threshold - FLUXMESH_MIN_SLIP_THRESHOLD) < 1e-12);
    assert(fabs(ctrl.grip_gain      - FLUXMESH_MIN_GRIP_GAIN)      < 1e-12);
    assert(fabs(ctrl.decay_rate     - FLUXMESH_MIN_DECAY_RATE)     < 1e-12);
    printf("[PASS] 4. Lower Bound Clamped         -> Thresh=%.4f | Gain=%.4f | Decay=%.4f\n",
           ctrl.slip_threshold, ctrl.grip_gain, ctrl.decay_rate);

    printf("----------------------------------------------------------------------------------------\n");
    printf(" [RESULT] ALL 4 VLA GAIN GUARD TESTS PASSED\n");
    printf("========================================================================================\n");

    return 0;
}


/* !gcc -O3 -Wall test_gain_guards.c -lm -o test_gain_guards && ./test_gain_guards */
