"""Wrench-space pulse modulation while a track holds the attitude.

Per-thruster credit delivers each thruster's average duty, but the allocator moves a small attitude torque between thrusters from one control period to the next, so credit builds below the minimum pulse on many thrusters and fires seconds later, unrelated to the torque then commanded; the tracked sensor is left with almost none of the torque it asked for (session fa3b26d1). While a track holds the attitude the modulator instead accumulates the commanded wrench impulse and fires, among the thrusters the allocator chose, the minimum pulses that most reduce the weighted remaining error, so the delivered wrench follows the command and pairs that cancel fire together.

One source serves the reference loop and, compiled, the integration kernel, so it calls nothing but math and numpy.
"""

import math


def modulate(fire, candidates, error, columns, duty, step, minimum, weights, cap):
    """Add the step's commanded wrench impulse to error, then mark in fire the candidates whose minimum pulses, chosen greedily, most reduce the weighted error and take their impulse from it; the error is held within cap times the largest single pulse. Returns how many fired."""
    count = candidates.shape[0]
    for k in range(6):
        impulse = 0.0
        for i in range(count):
            impulse += columns[k, i] * duty[i]
        error[k] += impulse * step
    largest = 0.0
    for i in range(count):
        size = 0.0
        for k in range(6):
            size += (weights[k] * columns[k, i]) ** 2
        largest = max(largest, math.sqrt(size))
    bound = cap * largest * minimum
    total = 0.0
    for k in range(6):
        total += (weights[k] * error[k]) ** 2
    total = math.sqrt(total)
    if total > bound > 0.0:
        for k in range(6):
            error[k] *= bound / total
    fired = 0
    while True:
        base = 0.0
        for k in range(6):
            base += (weights[k] * error[k]) ** 2
        best, best_value = -1, base
        for i in range(count):
            if not candidates[i] or fire[i]:
                continue
            value = 0.0
            for k in range(6):
                value += (weights[k] * (error[k] - columns[k, i] * minimum)) ** 2
            if value < best_value:
                best, best_value = i, value
        if best < 0:
            break
        fire[best] = True
        for k in range(6):
            error[k] -= columns[k, best] * minimum
        fired += 1
    return fired
